"""HackerNews tech digest: curate front-page tech news, summarize it in French,
generate a short podcast audio, and email both to the user's Gmail inbox.

Triggered on demand (no schedule). The workflow runs on behalf of the triggering
user so the Gmail connector resolves their own account credentials.
"""

import asyncio
import base64
import datetime
import json

import mistralai.workflows as workflows
import pydantic
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    SystemMessage,
    UserMessage,
    chat_parse_to_model,
    get_mistral_client,
    mistralai_chat_complete,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ToolCallClient,
    connector,
    uses_connectors,
)

with workflows.workflow.unsafe.imports_passed_through():
    import httpx

gmail = connector("gmail")

HN_API_BASE = "https://hacker-news.firebaseio.com/v0"
HN_ITEM_LIMIT = 45
CURATION_MODEL = "mistral-medium-latest"
TTS_MODEL = "voxtral-mini-tts-3-0"
TTS_VOICE_ID = "voice_592"
MAX_ATTACHMENT_BYTES = 3_000_000
DEFAULT_RECIPIENT = "f.desenclos@gmail.com"


class HnItem(pydantic.BaseModel):
    id: int
    title: str
    url: str | None = None
    by: str | None = None
    score: int = 0
    descendants: int = 0


class TechStory(pydantic.BaseModel):
    title: str
    title_fr: str
    url: str
    summary_fr: str
    points: int
    comments: int


class CuratedStories(pydantic.BaseModel):
    stories: list[TechStory]


class HnDigestInput(pydantic.BaseModel):
    recipient_email: str | None = None
    max_stories: int = pydantic.Field(default=8, ge=3, le=15)
    dry_run: bool = False


class PodcastAudio(pydantic.BaseModel):
    audio_b64: str
    size_bytes: int


class HnDigestOutput(pydantic.BaseModel):
    recipient: str
    dry_run: bool
    stories: list[TechStory]
    podcast_script: str
    podcast_audio_bytes: int
    email_sent: bool = False
    message_id: str | None = None


@workflows.activity(
    name="fetch-hn-front-page",
    start_to_close_timeout=datetime.timedelta(seconds=90),
)
async def fetch_hn_front_page(item_limit: int = HN_ITEM_LIMIT) -> list[HnItem]:
    async with httpx.AsyncClient(timeout=30) as client:
        ids_response = await client.get(f"{HN_API_BASE}/topstories.json")
        ids_response.raise_for_status()
        ids = ids_response.json()[:item_limit]

        responses = await asyncio.gather(
            *[client.get(f"{HN_API_BASE}/item/{item_id}.json") for item_id in ids]
        )
    items = [
        HnItem.model_validate(response.json())
        for response in responses
        if response.status_code == 200 and response.json() is not None
    ]
    return [item for item in items if item.title]


@workflows.activity(
    name="curate-tech-stories",
    start_to_close_timeout=datetime.timedelta(seconds=180),
)
async def curate_tech_stories(items: list[HnItem], max_stories: int) -> list[TechStory]:
    payload = "\n".join(
        f"- {item.title} | {item.url or 'https://news.ycombinator.com/item?id=' + str(item.id)}"
        f" | {item.score} points | {item.descendants} commentaires"
        for item in items
    )
    request = ChatCompletionRequest(
        model=CURATION_MODEL,
        messages=[
            SystemMessage(
                content=(
                    "Tu es le rédacteur en chef d'une newsletter quotidienne dédiée à "
                    "l'actualité du secteur technologique. Tu ne sélectionnes que des "
                    "nouvelles, jamais des contenus personnels."
                )
            ),
            UserMessage(
                content=(
                    "Voici les titres de la page d'accueil de HackerNews :\n"
                    f"{payload}\n\n"
                    "Sélectionne les histoires qui constituent de véritables actualités "
                    "du secteur tech : entreprises et produits technologiques, matériel, "
                    "logiciels, intelligence artificielle, cybersécurité, sciences "
                    "informatiques appliquées, régulation du numérique.\n\n"
                    "Exclus systématiquement : les blogs personnels et les récits "
                    "personnels, les essais et tribunes d'opinion, les tutoriels, les "
                    "annonces de carrière ou d'embauche, les discussions sans valeur "
                    "d'actualité, et tout sujet hors tech.\n\n"
                    f"Classe les histoires retenues par pertinence décroissante et garde "
                    f"au maximum {max_stories} histoires. S'il y en a moins, garde "
                    "seulement celles qui sont éligibles. Ne jamais en inventer.\n\n"
                    "Pour chaque histoire retenue, remplis : title (titre original), "
                    "title_fr (titre traduit en français), url (lien à partager), "
                    "summary_fr (résumé en français de 1 à 2 phrases, factuel), points "
                    "et comments (valeurs fournies)."
                )
            ),
        ],
    )
    curated = await chat_parse_to_model(CuratedStories, request)
    return curated.stories


@workflows.activity(
    name="write-podcast-script",
    start_to_close_timeout=datetime.timedelta(seconds=180),
)
async def write_podcast_script(stories: list[TechStory]) -> str:
    payload = "\n".join(
        f"{index}. {story.title_fr} — {story.summary_fr}" for index, story in enumerate(stories, start=1)
    )
    request = ChatCompletionRequest(
        model=CURATION_MODEL,
        messages=[
            SystemMessage(
                content=(
                    "Tu écris les scripts d'un podcast quotidien d'actualité tech en "
                    "français, inspiré de HackerNews."
                )
            ),
            UserMessage(
                content=(
                    "Écris le script de l'épisode du jour, en français, pour un audio "
                    "de 1 à 2 minutes (entre 220 et 300 mots).\n\n"
                    "Titres du jour, dans l'ordre :\n"
                    f"{payload}\n\n"
                    "Contraintes :\n"
                    "- Ton dynamique et naturel, pensé pour l'oral : phrases courtes.\n"
                    "- Une accroche brève en ouverture, puis chaque titre avec une "
                    "phrase de contexte, dans l'ordre donné.\n"
                    "- Une conclusion d'une seule phrase en clôture.\n"
                    "- Texte brut uniquement : pas de titres de sections, pas de "
                    "puces, pas d'émojis, pas de didascalies, pas de nom de "
                    "présentateur.\n"
                    "- Écris les nombres et les sigles comme ils se prononcent quand "
                    "c'est nécessaire."
                )
            ),
        ],
    )
    response = await mistralai_chat_complete(request)
    script = (response.choices[0].message.content or "").strip()
    if not script:
        raise workflows.WorkflowError("The podcast script generation returned no content")
    return script


@workflows.activity(
    name="generate-podcast-audio",
    start_to_close_timeout=datetime.timedelta(seconds=420),
)
async def generate_podcast_audio(script: str) -> PodcastAudio:
    client = get_mistral_client()
    response = await client.audio.speech.complete_async(
        model=TTS_MODEL,
        input=script,
        voice_id=TTS_VOICE_ID,
        response_format="mp3",
    )
    audio = base64.b64decode(response.audio_data)
    if not audio:
        raise workflows.WorkflowError("The speech generation returned no audio")
    if len(audio) > MAX_ATTACHMENT_BYTES:
        raise workflows.WorkflowError(
            f"Generated audio is {len(audio)} bytes, above the "
            f"{MAX_ATTACHMENT_BYTES}-byte Gmail attachment limit"
        )
    return PodcastAudio(audio_b64=base64.b64encode(audio).decode(), size_bytes=len(audio))


def build_digest_email_html(stories: list[TechStory]) -> str:
    rows = "".join(
        f"""
        <li style="margin-bottom:18px;">
          <a href="{story.url}" style="font-size:16px;font-weight:bold;color:#1a0dab;text-decoration:none;">{story.title_fr}</a>
          <div style="color:#555;font-size:14px;margin-top:4px;">{story.summary_fr}</div>
          <div style="color:#999;font-size:12px;margin-top:2px;">
            {story.points} points · {story.comments} commentaires sur
            <a href="{story.url}" style="color:#999;">HackerNews</a>
          </div>
        </li>
        """
        for story in stories
    )
    return f"""
    <html>
      <body style="font-family:Arial,Helvetica,sans-serif;color:#222;max-width:640px;">
        <h2 style="color:#ff6600;">L'actu tech du jour — HackerNews</h2>
        <p>Les actualités du secteur tech qui ont marqué la page d'accueil de HackerNews :</p>
        <ol style="padding-left:20px;">{rows}</ol>
        <p style="color:#555;font-size:14px;">
          🎧 Le podcast audio du jour (1 à 2 minutes) est joint à cet e-mail :
          <strong>hn-tech-podcast.mp3</strong>
        </p>
      </body>
    </html>
    """


def build_digest_email_text(stories: list[TechStory]) -> str:
    lines = ["L'actu tech du jour — HackerNews", ""]
    for index, story in enumerate(stories, start=1):
        lines.append(f"{index}. {story.title_fr}")
        lines.append(f"   {story.summary_fr}")
        lines.append(f"   {story.url} ({story.points} points, {story.comments} commentaires)")
    lines.append("")
    lines.append("Le podcast audio du jour (1 à 2 minutes) est joint : hn-tech-podcast.mp3")
    return "\n".join(lines)


@workflows.activity(
    name="send-digest-email",
    start_to_close_timeout=datetime.timedelta(seconds=90),
    retry_policy_max_attempts=1,
)
async def send_digest_email(
    recipient: str,
    subject: str,
    html_body: str,
    text_body: str,
    audio_b64: str,
    audio_filename: str,
    gmail_client: ToolCallClient = Depends(gmail),
) -> str | None:
    result = await gmail_client.call_tool(
        tool_name="send_email",
        arguments={
            "to": [recipient],
            "subject": subject,
            "htmlBody": html_body,
            "body": text_body,
            "attachments": [
                {
                    "content": audio_b64,
                    "filename": audio_filename,
                    "mimeType": "audio/mpeg",
                }
            ],
        },
    )
    content = result.get("content") if isinstance(result, dict) else None
    if not content:
        return None
    try:
        sent = json.loads(content[0]["text"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return None
    message_id = sent.get("id") if isinstance(sent, dict) else None
    return str(message_id) if message_id else None


@workflows.workflow.define(name="hn-tech-digest", on_behalf_of=True)
@uses_connectors(gmail)
class HnTechDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, params: HnDigestInput) -> HnDigestOutput:
        items = await fetch_hn_front_page(HN_ITEM_LIMIT)
        stories = await curate_tech_stories(items, params.max_stories)
        script = await write_podcast_script(stories)
        audio = await generate_podcast_audio(script)

        today = workflows.workflow.now().strftime("%Y-%m-%d")
        audio_filename = f"hn-tech-podcast-{today}.mp3"
        recipient = params.recipient_email or DEFAULT_RECIPIENT
        subject = f"Actu tech du {today} — HackerNews"

        message_id: str | None = None
        if not params.dry_run:
            message_id = await send_digest_email(
                recipient=recipient,
                subject=subject,
                html_body=build_digest_email_html(stories),
                text_body=build_digest_email_text(stories),
                audio_b64=audio.audio_b64,
                audio_filename=audio_filename,
            )

        return HnDigestOutput(
            recipient=recipient,
            dry_run=params.dry_run,
            stories=stories,
            podcast_script=script,
            podcast_audio_bytes=audio.size_bytes,
            email_sent=message_id is not None,
            message_id=message_id,
        )
