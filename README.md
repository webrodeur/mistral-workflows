# mistral-workflows

Workflows Mistral déployés sur Mistral Cloud.

## hn-tech-digest

Résume l'actualité tech de la page d'accueil de HackerNews et l'envoie par e-mail
Gmail, accompagnée d'un podcast audio en français (1 à 2 minutes, voix Marie via
`voxtral-mini-tts-3-0`).

- **Filtrage** : seules les actualités du secteur tech sont conservées (entreprises,
  produits, IA, sécurité, matériel, logiciels, régulation du numérique) ; les blogs
  personnels, tribunes, tutoriels et sujets hors tech sont exclus.
- **E-mail** : envoyé depuis le compte Gmail connecté (`f.desenclos@gmail.com` par
  défaut, surchargeable via `recipient_email`), avec le MP3 en pièce jointe.
- **Déclenchement** : à la demande uniquement (aucune planification).

### Entrées (`HnDigestInput`)

| Champ             | Défaut | Rôle                                          |
| ----------------- | ------ | --------------------------------------------- |
| `recipient_email` | —      | Destinataire (défaut : compte Gmail connecté) |
| `max_stories`     | `8`    | Nombre max d'histoires (3 à 15)               |
| `dry_run`         | `true` visé à la main | `true` : prépare tout sans envoyer l'e-mail |

### Développement

```bash
bun install
cd apps/worker
uv run --all-packages pytest tests/ -q
```

Contrôles statiques : `bunx nx run worker:semgrep`, `uvx ruff check apps/worker/`,
`uvx ruff format --check apps/worker/`.

Scaffolding généré par `mistral workflows init` ; voir
`.agents/skills/capability-workflows/SKILL.md` pour les conventions du SDK.
