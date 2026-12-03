"""Tests for the HackerNews tech digest workflow.

External effects (HN API, LLM calls, speech generation, Gmail) are faked; the
workflow itself runs on an in-memory test worker in dry-run mode.
"""

import asyncio
import base64
from datetime import timedelta
from types import SimpleNamespace

import pytest
import worker.workflows.hn_digest as hn_digest
from mistralai.workflows.testing import create_test_worker
from support.http_clients import patch_http_send

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=30)

HN_ITEMS = [
    {
        "id": 1,
        "type": "story",
        "title": "New chip doubles inference throughput",
        "url": "https://example.com/chip",
        "by": "alice",
        "score": 420,
        "descendants": 130,
    },
    {
        "id": 2,
        "type": "story",
        "title": "Show HN: I built a todo app for myself",
        "url": None,
        "by": "bob",
        "score": 12,
        "descendants": 3,
    },
    {
        "id": 3,
        "type": "story",
        "title": "A critical vulnerability in a popular TLS library",
        "url": "https://example.com/cve",
        "by": "carol",
        "score": 350,
        "descendants": 90,
    },
]

CURATED_STORIES = [
    hn_digest.TechStory(
        title="New chip doubles inference throughput",
        title_fr="Une nouvelle puce double le débit d'inférence",
        url="https://example.com/chip",
        summary_fr="Le fabricant annonce une puce qui double le débit d'inférence des modèles.",
        points=420,
        comments=130,
    ),
    hn_digest.TechStory(
        title="A critical vulnerability in a popular TLS library",
        title_fr="Une faille critique dans une bibliothèque TLS répandue",
        url="https://example.com/cve",
        summary_fr="Une faille critique permet l'exécution de code à distance ; un correctif est disponible.",
        points=350,
        comments=90,
    ),
]


def _fake_hn_send(monkeypatch: pytest.MonkeyPatch) -> None:
    async def send(self, request, **kwargs):
        path = str(request.url.path)
        if path.endswith("topstories.json"):
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: [item["id"] for item in HN_ITEMS],
            )
        item_id = int(path.rsplit("/", 1)[-1].split(".")[0])
        payload = next(item for item in HN_ITEMS if item["id"] == item_id)
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: payload,
        )

    patch_http_send(monkeypatch, send)


async def test_fetch_hn_front_page_returns_stories(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_hn_send(monkeypatch)
    items = await hn_digest.fetch_hn_front_page(3)
    assert [item.id for item in items] == [1, 2, 3]
    assert items[0].score == 420


async def test_fetch_hn_front_page_tolerates_missing_items(monkeypatch: pytest.MonkeyPatch) -> None:
    async def send(self, request, **kwargs):
        if str(request.url.path).endswith("topstories.json"):
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: [1, 99])
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: None if "99" in str(request.url.path) else HN_ITEMS[0],
        )

    patch_http_send(monkeypatch, send)
    items = await hn_digest.fetch_hn_front_page(2)
    assert [item.id for item in items] == [1]


async def test_curate_tech_stories_uses_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_requests = []

    async def fake_parse(model, request):
        seen_requests.append(request)
        return hn_digest.CuratedStories(stories=CURATED_STORIES)

    monkeypatch.setattr(hn_digest, "chat_parse_to_model", fake_parse)
    items = [
        hn_digest.HnItem(
            id=1,
            title="New chip doubles inference throughput",
            url="https://example.com/chip",
            score=420,
            descendants=130,
        )
    ]
    stories = await hn_digest.curate_tech_stories(items, max_stories=8)
    assert len(stories) == 2
    assert stories[0].title_fr.startswith("Une nouvelle puce")
    prompt = seen_requests[0].messages[-1].content
    assert "blogs personnels" in prompt
    assert "8" in prompt


async def test_write_podcast_script_returns_clean_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_chat_complete(request):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Bonjour, voici l'actu tech du jour."))]
        )

    monkeypatch.setattr(hn_digest, "mistralai_chat_complete", fake_chat_complete)
    script = await hn_digest.write_podcast_script(CURATED_STORIES)
    assert script == "Bonjour, voici l'actu tech du jour."


async def test_write_podcast_script_rejects_empty_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_chat_complete(request):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])

    monkeypatch.setattr(hn_digest, "mistralai_chat_complete", fake_chat_complete)
    with pytest.raises(hn_digest.workflows.WorkflowError):
        await hn_digest.write_podcast_script(CURATED_STORIES)


async def test_generate_podcast_audio_encodes_mp3(monkeypatch: pytest.MonkeyPatch) -> None:
    audio_bytes = b"ID3" + b"\x00" * 256

    class FakeSpeech:
        async def complete_async(self, **kwargs):
            assert kwargs["voice_id"] == hn_digest.TTS_VOICE_ID
            assert kwargs["response_format"] == "mp3"
            return SimpleNamespace(audio_data=base64.b64encode(audio_bytes).decode())

    class FakeAudio:
        speech = FakeSpeech()

    class FakeClient:
        audio = FakeAudio()

    monkeypatch.setattr(hn_digest, "get_mistral_client", lambda: FakeClient())
    audio = await hn_digest.generate_podcast_audio("Un script de test.")
    assert audio.size_bytes == len(audio_bytes)
    assert base64.b64decode(audio.audio_b64) == audio_bytes


async def test_generate_podcast_audio_rejects_oversized_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oversized = b"\x00" * (hn_digest.MAX_ATTACHMENT_BYTES + 1)

    class FakeSpeech:
        async def complete_async(self, **kwargs):
            return SimpleNamespace(audio_data=base64.b64encode(oversized).decode())

    class FakeClient:
        audio = SimpleNamespace(speech=FakeSpeech())

    monkeypatch.setattr(hn_digest, "get_mistral_client", lambda: FakeClient())
    with pytest.raises(hn_digest.workflows.WorkflowError, match="attachment limit"):
        await hn_digest.generate_podcast_audio("Un script trop sonore.")


def test_digest_email_contains_stories() -> None:
    html = hn_digest.build_digest_email_html(CURATED_STORIES)
    text = hn_digest.build_digest_email_text(CURATED_STORIES)
    assert "Une nouvelle puce double le débit d'inférence" in html
    assert "https://example.com/cve" in html
    assert "hn-tech-podcast.mp3" in html
    assert "2. Une faille critique" in text
    assert "350 points" in text


async def test_digest_dry_run_assembles_output_without_email(
    temporal_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_hn_send(monkeypatch)

    async def fake_parse(model, request):
        return hn_digest.CuratedStories(stories=CURATED_STORIES)

    async def fake_chat_complete(request):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Bonjour, voici votre brief tech."))]
        )

    class FakeSpeech:
        async def complete_async(self, **kwargs):
            return SimpleNamespace(audio_data=base64.b64encode(b"mp3-bytes").decode())

    class FakeClient:
        audio = SimpleNamespace(speech=FakeSpeech())

    monkeypatch.setattr(hn_digest, "chat_parse_to_model", fake_parse)
    monkeypatch.setattr(hn_digest, "mistralai_chat_complete", fake_chat_complete)
    monkeypatch.setattr(hn_digest, "get_mistral_client", lambda: FakeClient())

    async with create_test_worker(
        temporal_env,
        workflows=[hn_digest.HnTechDigestWorkflow],
        activities=[
            hn_digest.fetch_hn_front_page,
            hn_digest.curate_tech_stories,
            hn_digest.write_podcast_script,
            hn_digest.generate_podcast_audio,
        ],
    ):
        handle = await temporal_env.client.start_workflow(
            "hn-tech-digest",
            hn_digest.HnDigestInput(recipient_email="test@example.com", dry_run=True).model_dump(),
            id="test-hn-digest-dry-run",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=30)

    assert result["dry_run"] is True
    assert result["recipient"] == "test@example.com"
    assert result["email_sent"] is False
    assert result["message_id"] is None
    assert len(result["stories"]) == 2
    assert result["podcast_script"] == "Bonjour, voici votre brief tech."
    assert result["podcast_audio_bytes"] == 9
