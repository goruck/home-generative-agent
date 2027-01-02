# Installation

- [HACS (Recommended)](#hacs-recommended)
  - [Required Steps](#required-steps)
  - [Optional Apps](#optional-apps)
    - [Hardware tiers](#hardware-tiers)
- [Manual Install](#manual-install)
- [Troubleshooting](#troubleshooting)

---

## HACS (Recommended)

### Required Steps

**1. Install the [PostgreSQL with pgvector](https://github.com/goruck/addon-postgres-pgvector/tree/main/postgres_pgvector) app.**

> **Requires Home Assistant OS or Supervised** (apps are not available on HA Container or Core). Apps were called add-ons prior to HA 2026.2 — the terms are equivalent.

Click the button below and configure it according to the [app documentation](https://github.com/goruck/addon-postgres-pgvector/blob/main/postgres_pgvector/DOCS.md). This provides persistent conversation memory and vector similarity search.

[![Add add-on repository](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fgoruck%2Faddon-postgres-pgvector)

> If the button doesn't work, add the repository manually: **Settings → Apps → App Store → ⋮ → Repositories**, enter `https://github.com/goruck/addon-postgres-pgvector`, then search for and install `postgres_pgvector`.

**2. Install Home Generative Agent from HACS.**

It is available in the default HACS repository, or click the button below to open it directly.

[![Open in HACS](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=goruck&repository=https%3A%2F%2Fgithub.com%2Fgoruck%2Fhome-generative-agent&category=integration)

**3. Restart Home Assistant.**

**4. Add the integration.**

- Go to **Settings → Devices & Services**.
- Click **Add Integration** and search for **Home Generative Agent**.
- Complete the initial instruction-only setup screen.

> Only one Home Generative Agent entry is supported — its services, database, and Sentinel are one-per-home. Home Assistant will not offer the integration a second time once an entry exists.

> If you previously used the legacy single-entry flow, your settings are automatically migrated to the new subentry UI.

**5. Add a Model Provider.**

Click **+ Model Provider** on the integration page and configure at least one provider: OpenAI, Ollama, Gemini, Anthropic, or any OpenAI-compatible endpoint. The first provider is automatically assigned to all features with default models. A provider must exist before Setup will run — Setup aborts with a reminder otherwise.

**6. Open the integration page and click + Setup.**

- **Basic** enables all features (Conversation, Camera Image Analysis, Conversation Summary) with recommended defaults and creates the database subentry automatically.
- **Advanced** steps through each feature individually and includes a database configuration step.

**7. Set HGA as your voice assistant.**

- Go to **Settings → Voice Assistants**.
- Select **Home Generative Agent** as the conversation agent.

![Voice assistant config](../assets/hga_assist_config.png)

---

### Optional Apps

**Edge model server (Ollama or OpenAI-compatible)**

Run models locally for lower cost and latency.

- Install [Ollama](https://ollama.com/download) on your edge device, **or** run any OpenAI-compatible server (vLLM, llama.cpp, LiteLLM, etc.) and add it as an **OpenAI Compatible** provider.
- Pull the recommended Ollama models:

  ```bash
  ollama pull qwen3.8            # chat
  ollama pull qwen3.5:9b         # vision (VLM), summarization and the optional Sentinel Model
  ollama pull mxbai-embed-large  # embeddings
  ```

  These are the defaults new features are set up with, and they need about 26 GB of GPU memory together. With less, see [Hardware tiers](#hardware-tiers) before pulling `qwen3.8`.

- Other vision models in the list: `qwen3-vl:8b`, `qwen2.5vl:7b`, and the lighter `gemma3:4b` (needs Ollama 0.6+).

#### Hardware tiers

The memory budget covers **every** model on one Ollama server together. Measured with Ollama's `/api/ps` at HGA's default context size of 32,000 tokens: `qwen3.8` 19 GB, `qwen3.5:9b` 6 GB, `mxbai-embed-large` 0.6 GB.

| GPU memory | Chat | Vision, summary, Sentinel | Embeddings | Local total |
|---|---|---|---|---|
| More than 26 GB | `qwen3.8` | `qwen3.5:9b` | `mxbai-embed-large` | about 26 GB |
| 24 GB | `qwen3.8`, with a smaller context size | `qwen3.5:9b` | `mxbai-embed-large` | just over the card |
| Less than 24 GB (8 GB or more) | a cloud model | `qwen3.5:9b` | `mxbai-embed-large` | about 7 GB |

- **More than 26 GB** is the default set, and what the maintainer runs every day. Set `OLLAMA_MAX_LOADED_MODELS` to 3 or more on the Ollama server so the three models stay loaded together.
- **24 GB** has not been tested on an actual 24 GB card. The set is slightly too large for it, so Ollama moves part of a model to system RAM, or unloads one model to load another, and both are slow. Lower the Conversation feature's context size, or move a feature to a cloud provider. If you lower it, also set **Max tokens in chat context** in the integration's options below the new size, with room for the reply: HGA trims a conversation to that option, not to the model's context size, and Ollama cuts off what does not fit without an error.
- **Less than 24 GB**: add a cloud provider for Conversation and keep the other features on Ollama. Tested briefly on the maintainer's home with OpenAI `gpt-6.1-terra` for chat (results below): the local models took about 7 GB, and a camera question was answered by the local vision model. Camera images are analyzed on your server, but everything a conversation uses goes to the cloud provider: the messages, device states, camera descriptions, remembered facts and the summary of earlier turns.

**A smaller local chat model is not recommended.** It answers, but it gets devices wrong. The same 8 conversation turns on one home (lights, temperature, a door with a contact sensor but no lock, its history, a camera that does not exist, an unlock request) gave:

| Chat model | GPU memory | Time per turn | Wrong answers | Mistakes |
|---|---|---|---|---|
| `qwen3.8` | 19 GB | 4–10 s | 0 of 8 | none |
| `gpt-6.1-terra` (OpenAI) | none (cloud) | 2–8 s | 1 of 8 | tried to unlock a contact sensor, right after saying the door has no lock |
| `qwen3.5:9b` | 6 GB | 1–4 s | 3 of 8 | described a camera that does not exist; read a closed door as open; tried to unlock a contact sensor |
| `qwen4`, thinking off | 23 GB | 1–5 s | 1 of 8 | gave the wrong weekday; also miscounted cameras, see below |
| `qwen4`, thinking on | 23 GB | 1–15 s | 3 of 8 | gave the wrong weekday; did not say the door has no lock; dismissed real door openings as sensor bounces |
| `qwen3:14b` | 12 GB | 1–3 s | 5 of 8 | asked for the PIN to unlock a different lock than the one named; reported a lock that does not exist as unlocked; counted lock events as door openings |

Eight turns are enough to rule a model out, not to approve one. The [critical-action PIN](configuration.md#critical-action-pin) held every unlock attempt.

**A chat model that nearly fills the GPU starves the other features**, and it does not look like an error. With `qwen4` (a 37 GB download) on the maintainer's server, every Sentinel discovery cycle timed out for days and camera analysis fell back to the cloud; going back to `qwen3.8` fixed both at once. If you see timeouts or unexpected cloud fallbacks, check `ollama ps` while they happen. To run a larger chat model, move the other features to a second Ollama server, added as its own **Model Provider**.

**`qwen4` is fast, but not recommended for chat yet.** Tested on 2027-01-02 with `qwen4:latest` (35B-A3B, Q4_K_M) on Ollama 0.40.21 and a server with an RTX 4090 and an RTX 3090:

- **Accuracy:** asked "How many cameras do I have?" in a home with 6, it said 5 in 2 of 6 tries with thinking off. With thinking on it was right 6 of 6 times, but it made the mistakes in the table. `qwen3.8` was right 9 of 9 times.
- **Speed:** it generated 110–123 tokens per second against 89–114 for `qwen3.8`, and read a prompt of about 7,000 tokens more than twice as fast.
- **Memory:** it used about 23 GB, all on the GPU, at a context size of 32,000. Lowering that to 16,000 saved no memory.
- **Loading is the slow part.** Loading `qwen4` took up to 17 seconds and unloaded the vision and embedding models each time. Loaded first, it left room for both, about 29.5 GB in total. If you try it, set the Conversation feature's keep-alive to `-1` so that it stays loaded; the default of 300 seconds unloads it after 5 quiet minutes. It then holds that memory all the time.
- **Save the thinking setting twice.** Changing the model drops the thinking setting, so save the feature with the new model, then open it again and set thinking.

**Give features that share a model the same context size.** Vision, summary and Sentinel run `qwen3.5:9b` by default. Ollama loads a model at one context size, so a request with another size reloads it, and features with different sizes make it reload over and over.

**Keep `mxbai-embed-large` on every tier.** It is small, and the memory store is created for its vector size (1024), so a 768-size model such as `nomic-embed-text` cannot write to an existing store.

**Local speech server (STT and TTS)**

HGA has its own speech-to-text and text-to-speech engines for Assist pipelines. Each can use the OpenAI API or a local OpenAI-compatible server such as [Speaches](https://speaches.ai/), which serves faster-whisper for STT and Kokoro or piper voices for TTS from one container. The server can run on any machine Home Assistant can reach — it does not have to be the box that runs Ollama or your other models, and it needs no GPU for piper voices or small whisper models. Setup, a ready-to-use `docker-compose` example, and model notes are in the [configuration guide](configuration.md#speech-to-text-stt).

**Automation blueprints**

Install the Blueprints from the `blueprints/` directory to create automations that converse directly with the agent. The agent can also create automations for you from conversation without the blueprints. Import each YAML via **Settings → Automations & Scenes → Blueprints** and create automations from the imported blueprints.

**Face recognition**

- Install [face-service](https://github.com/goruck/face-service) on your edge device.
- Enable the `face_recognition` option (off by default) and set the face-service URL in the integration's options.
- Enroll people via **Developer Tools → Actions → Enroll Person** in the HA UI, or with the enroll card. Only an administrator can enroll a face.
- Note: Sentinel's unknown-person rules key on face recognition and never fire while it is disabled.
- HGA loads its dashboard cards itself, so there is no resource to register. They load when Home Assistant starts, even if the integration's setup fails; a card then shows an error when used instead of working. Add `custom:hga-enroll-card` for enrollment or `custom:hga-proposals-card` for Sentinel proposals to any dashboard. If you added an `/hga-card/...` or `/hga-enroll-card/...` entry under **Settings → Dashboards → Resources**, remove it after updating: a cached copy of the old file can otherwise load first and bring back the old card.

---

## Manual Install

1. Install PostgreSQL with pgvector as shown in step 1 above.
2. Open your HA configuration directory (where `configuration.yaml` lives).
3. Create a `custom_components` directory if it does not already exist.
4. Inside `custom_components`, create a subdirectory named `home_generative_agent`.
5. Download all files from `custom_components/home_generative_agent/` in this repository.
6. Place the downloaded files into the new directory.
7. Restart Home Assistant.
8. Go to **Settings → Devices & Services**, click **Add Integration**, and search for **Home Generative Agent**.
9. Follow steps 4–7 from the [Required Steps](#required-steps) above.

---

## Troubleshooting

### "Cannot reach the PostgreSQL database yet"

If the integration cannot connect to its database when it starts or reloads, its card shows **Failed to set up, will retry** with this message and the server's reason, for example `Connection refused` or `password authentication failed for user "ha_user"`. Home Assistant retries on its own, so a database that starts after Home Assistant, or restarts during a reload, is picked up without a manual reload. While Home Assistant is still starting, the first retry comes once startup finishes; after that it waits 5 seconds at first and longer each time, up to every 10 minutes. If the message persists, check that the database is running and that the Database subentry's host, port, user, password and database name are correct. Saving corrected settings there reloads the integration at once.

If the card instead says **The Database settings were rejected before connecting**, a setting is one PostgreSQL does not accept, usually an unknown name under the Database subentry's extra connection parameters. Fix it there; setup is not retried until you do.

### Using your own PostgreSQL

You can point the Database subentry at any PostgreSQL server instead of the bundled app, for example a container or a Kubernetes cluster. It needs:

- **pgvector installed on the server.** Images such as `pgvector/pgvector` include it; the official `postgres` image does not. If it is missing, setup fails with "does not have the pgvector extension installed".
- **The `vector` extension enabled in the integration's database.** An extension applies only to the database it was created in. Enabling it requires a superuser, so do it once, connected to the integration's database:

  ```sql
  -- Run as a superuser, connected to the integration's database.
  CREATE EXTENSION IF NOT EXISTS vector;
  ```

  If it is not enabled there, setup enables it when its user is allowed to. Otherwise setup fails with "The pgvector extension is not enabled in PostgreSQL database …". With the CloudNativePG operator, put the statement under `bootstrap.initdb.postInitApplicationSQL`, which runs in the application database. `postInitSQL` runs in the `postgres` database, so the extension it creates does not reach yours.
- **A database owned by the integration's user.** That user creates the tables on first startup (see the next section). It does not need to be a superuser.

After fixing either pgvector problem, reload the integration.

The integration's database connections check that the server is still there and give up after about a minute if it vanished without closing them (power loss, a paused VM, a network drop). To use other timings, add `keepalives_idle`, `keepalives_interval`, `keepalives_count` or `tcp_user_timeout` under **Database connection params** (the Database step of **+ Setup** → **Advanced setup**); each one you set replaces the integration's value, and setting any of the first three also leaves out the integration's `tcp_user_timeout`, which would otherwise cut those timings short. They have no effect over a Unix socket, and a proxy or connection pooler between Home Assistant and PostgreSQL answers the checks itself.

### Database tables owned by the PostgreSQL superuser

The integration's tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `store`, `store_vectors`, and their `*_migrations` tables) must be owned by the database user configured in the integration (default `hga`). If they were created by the `postgres` superuser instead — common when tables are created manually during troubleshooting — the LangGraph schema migrations run by `store.setup()` fail silently on startup due to insufficient privileges, and features that depend on the store (memory, tool index, vector search) degrade or crash.

Fix: connect to the integration's database as the superuser and transfer ownership of all tables to the configured user, then reload the integration:

```sql
-- Run as the postgres superuser, connected to the integration's database.
-- Replace hga if you configured a different database user.
DO $$
DECLARE t record;
BEGIN
  FOR t IN SELECT tablename FROM pg_tables WHERE schemaname = 'public'
  LOOP
    EXECUTE format('ALTER TABLE public.%I OWNER TO hga;', t.tablename);
  END LOOP;
END $$;
```

To avoid the problem entirely, let the integration create its own tables: create only the database and user, grant the user ownership of the database (`ALTER DATABASE <db> OWNER TO hga;`), and let the first startup run the migrations.
