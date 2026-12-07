# Sentinel — Proactive Anomaly Detection

Sentinel watches your home continuously and sends you alerts when something looks wrong. It combines deterministic rules (always reliable, never requires LLM) with optional LLM-powered triage, baseline statistics, and discovery of new rule candidates.

**Safety invariant:** Deterministic rules always detect. The LLM never mutates findings or executes actions. Optional triage may only suppress notification *delivery* — it cannot alter any finding field — and it fails open (on error, the finding is always notified).

Sentinel is a singleton service per Home Generative Agent config entry. Configure exactly one Sentinel subentry.

- [Quick Setup](#quick-setup)
- [Pipeline Architecture](#pipeline-architecture)
- [Built-in Static Rules](#built-in-static-rules)
- [Notification Behavior](#notification-behavior)
- [LLM Triage (Optional)](#llm-triage-optional)
- [Baseline Collection (Optional)](#baseline-collection-optional)
- [Action Flows](#action-flows)
- [Blueprints](#blueprints)
- [Supported Generated Rule Templates](#supported-generated-rule-templates)
- [Discovery, Deduplication, and Proposals](#discovery-deduplication-and-proposals)
- [Services Reference](#services-reference)
- [Health Sensor](#health-sensor)
- [Proposals Dashboard Card](#proposals-dashboard-card)
- [Troubleshooting](#troubleshooting)

---

## Quick Setup

1. Open **Settings → Devices & Services → Home Generative Agent**.
2. Click **+ Sentinel**.
3. Choose a setup mode:
   - **Basic** — enables anomaly alerting with recommended defaults. Configure only the essentials: notify service, daily digest toggle and time, and an optional level-increase PIN. A PIN entered here is required before the `sentinel_set_autonomy_level` service can raise the autonomy level above both the current level and the configured one (returning to the configured level after lowering it needs no PIN). Setting the level in Advanced setup does not ask for it.
   - **Advanced** — exposes all options: detection interval, cooldowns, quiet hours, triage, baseline, discovery, network security audit thresholds, camera entry links, and entity exclusions. All fields pre-populate with current values when reconfiguring.
4. Optionally enable Discovery, Triage, and Baseline via **Advanced** setup or by reconfiguring later (see sections below).
5. Save. Sentinel starts automatically — no HA restart required.

> **Removing Sentinel:** Delete the Sentinel subentry from the integration page. Background tasks stop immediately and monitoring is disabled. The `sentinel_health` sensor transitions to `disabled`.

### Autonomy Levels

The autonomy level controls how much Sentinel is allowed to do on your behalf:

| Level | Behaviour | Safeguards |
|---|---|---|
| `0` — Passive | Detection runs and findings are recorded, but no finding alerts (or daily digest) are sent and no actions are taken | Silences alerts, not baseline or one-time setup notices; useful for testing rules without alert fatigue |
| `1` — Notify only *(default)* | Mobile push and persistent HA notifications on findings | Triage (if enabled) may suppress low-value alerts; all actions are user-initiated |
| `2` / `3` — Automatic actions (dry run only) | Notifications exactly as at level 1. These levels are where Sentinel would itself run the actions a finding's rule names, on the devices it names (a finding's suggested actions are advice and are never called). Sentinel does not act on its own yet: what exists today is the [dry run](#dry-run-of-automatic-actions), which adds a line to the alert saying what Sentinel would have done. | Neither a dry run nor, when automatic actions arrive, Sentinel itself will ever run a critical action, whatever is allowed: anything a Critical Action PIN rule covers (unlocking, opening a door, gate or garage), any alarm panel, cover, valve, siren or button action, any lock action other than locking, any `homeassistant.*` call, and anything that starts a script, scene or automation, including a switch whose template action, or an automation it triggers, does one of those ([#831](https://github.com/goruck/home-generative-agent/issues/831)). The relay that moves one of those devices is held with it as far as Sentinel can read it: the switch under a switch-as-cover, valve, siren or lock, what a template cover or lock drives, a group holding either, and another wrapper of it. This part is best effort, not a guarantee: only put devices on an automatic-action list that you would let run unattended. If a switch-as-X entry or a template cover's or lock's actions cannot be read in full (a templated target, for example), no automatic action runs at all until they can. A finding whose action is refused is still sent as an alert. PIN protection for level increase via `sentinel_require_pin_for_level_increase`. |

Set the level Sentinel normally runs at with **Autonomy level** in Sentinel's Advanced setup (`sentinel_autonomy_level`, default 1). It holds across restarts and Basic setup re-runs. At 0, findings are still detected and recorded in the audit, but finding alerts and the daily digest stop. Alerts already waiting in a batch are dropped, and a warning in the log lists their kinds. Nothing seen at 0 is lost. A change (a new device or unknown client, a new admin or token, a public IP or port-mapping change) stays owed and alerts once you raise the level, one alert per kind of change, even if it was undone while Sentinel was at 0 (a port mapping added and removed again, the public IP changing and changing back, a device paired and removed) ([#799](https://github.com/goruck/home-generative-agent/issues/799)). A change that is still there alerts as usual. One that is gone is told in an alert that starts with when it was seen (and, for devices, clients and accounts, how many) and says it may have been undone since. For devices, clients and accounts it lists every one seen and not already reported, keeps the highest severity seen (a device that joined while nobody was home stays high), and points to the trust device service instead of a **Trust device** button; a device or client you trust while Sentinel is at 0 is left out. For a public IP or port-mapping change it tells each change seen, so an address that changed and changed back twice is told once, with when. A change stopped by a cooldown, quiet hours or a pending prompt is owed too, at any level ([#801](https://github.com/goruck/home-generative-agent/issues/801)): at level 1 a second admin token created and deleted inside the cooldown after the first one's alert is still told, starting with when it was seen while its alert was held back. A replay skips its kind's cooldown at most once per cooldown window (a live alert of its kind would otherwise keep pushing it back), still waits out quiet hours and a device cooldown **False Alarm** lengthened, does not restart its kind's cooldown, and has no snooze buttons, since a snooze mutes every alert of its kind; more port mappings counted from the same baseline are told once, not as one change undone. An owed alert is sent once a run of its rule no longer reports the change, and stays owed until it reaches you, or you snooze its kind, or you exclude its entity; anything else only postpones it. LLM triage never drops what was seen at level 0: a replay skips triage, and if triage stops the live alert for a change still there, the owed alert is sent instead. A change held back above level 0 is triage's call: if triage stops its live alert, it is not sent. A live alert still waiting keeps the devices, clients or accounts it names; a replay tells only the rest. At level 1 this means more pushes than before when changes come inside a cooldown: each kind can send one "held back" alert per cooldown window on top of its live alerts. While a rule cannot run (its data unreadable, or network checks turned off), its owed alerts wait. Each kind keeps up to 20 alerts: the first 19 seen and the latest. For a public IP or port-mapping change, each change past those replaces the latest. For devices, clients and accounts, later ones are added to the latest, up to 500, and described like the rest (only ones without a description are counted); past that, more are not kept. Each limit logs one warning. One kind never pushes out another. A replay names only the devices, clients or accounts still owed, each by its own description, so one told meanwhile (by a live alert, trusted, or excluded) is not named again ([#802](https://github.com/goruck/home-generative-agent/issues/802)), and it still says when one joined while nobody was home or at night. For network clients, an exclusion added since applies to that client alone, and a told or excluded client's cooldown no longer holds back the rest. An alert owed by an older version keeps its original wording until part of it is told; then what is left is counted, not named. Owed alerts are never dropped because their rule stopped running (network checks turned off, an integration broken or removed): a security change you never saw matters more than a late one. They wait, and the wait is visible: the `sentinel_health` sensor's `owed_change_alerts` attribute shows what is owed by kind (devices, clients or accounts, or changes for a public IP or port mappings), `owed_rules_idle_days` shows on how many days Sentinel ran without an owed kind's rule, and a warning is logged every 7 such days. Days Sentinel itself was not running do not count, and a rule that runs but whose alert is held (level 0, a cooldown), or that raised an error, is not idle. To stop waiting for a kind, snooze it. Owed alerts are kept in Sentinel's suppression state (`.storage/home_generative_agent_sentinel_suppression`); a downgrade to a release before this drops them. A condition that is still true starts its cooldown for its own device, so it is not recorded every cycle, does not mute other devices, and alerts again once that cooldown ends. If you set 0 while an alert is being prepared, it is not sent. Level 0 in force when Sentinel starts, from the setting or from a service call a reload kept, is logged as a warning. Baseline notices and one-time setup notices (an inventory established) still appear. The `sentinel_health` sensor's `autonomy_level` and `autonomy_override_expires` attributes show the level in force and when an override of it ends. A level set with `sentinel_set_autonomy_level` is an override of this one: it also ends when this setting changes.

Lowering the level with `sentinel_set_autonomy_level` is also the emergency stop for automatic actions. When the configured level is 2 or 3 and you set a level under 2, automatic actions stay stopped after the lowered level ends and through a restart: alerts come back, actions do not. They resume when you set level 2 or 3 with the service again (with the PIN, when the level-increase PIN is on) or change the configured level. `sensor.sentinel_health` shows the stop as `automatic_actions_stopped`. The service's response says whether they are stopped, and the call fails with an error if the stop could not be saved. If Sentinel's saved state cannot be read at start-up, a stop may have been lost with it, so Sentinel stops automatic actions and logs a warning. A downgrade to a release before this one drops the stop. Sentinel does not act on its own yet, so today a stop only ends the dry-run lines.

Runtime overrides from `sentinel_set_autonomy_level` are TTL-bounded (**Autonomy override duration**, `sentinel_runtime_override_ttl_minutes`, default 60 min) and kept in memory only, so a restart also ends them. They revert to the configured level automatically, or sooner for a raised level when the integration reloads (for example after saving Sentinel options); a lowered level is kept until its TTL. With the level-increase PIN on, only a call that includes the PIN can extend a raised level: re-requesting the current level without it keeps the original expiry.

#### Dry run of automatic actions

Sentinel does not act on its own yet ([#789](https://github.com/goruck/home-generative-agent/issues/789)). The dry run shows what it would do, so you can judge it before it can. With the dry run on, an alert whose action would have run carries one more line, for example *"Dry run: Sentinel would have run switch.turn_off on Drier, Iron."* Sentinel calls nothing. The alert is otherwise the same and keeps its buttons: **Execute** still hands the suggested action to the conversation agent, as on any alert, so tapping it does switch the plugs.

The one action today is turning off the [plugs you listed](#built-in-static-rules) once everyone has been away. To see it, in Sentinel's Advanced setup:

1. Pick the plugs in **Plugs to watch while everyone is away**.
2. Select the action in **Automatic actions allowed** (`sentinel_auto_execute_allowed_services`). Empty, the default, allows nothing.
3. Turn on **Dry run of automatic actions** (`sentinel_auto_exec_canary_mode`).
4. Set **Autonomy level** to 2 (level 3 does the same today).

The dry run answers as live execution would: it applies the same checks and reports nothing they refuse. An action is left to you, with no dry-run line, when its service is not allowed, when a target is missing or unavailable, when the data behind the finding is stale, when it is a critical action (see the table above), when the hourly limit is reached (**Most automatic actions per hour**, `sentinel_auto_execute_max_actions_per_hour`, default 5; the dry run counts what it would have run), when the same alert's action was already counted moments before (a repeat guard of about 15 minutes), or when automatic actions are [stopped](#autonomy-levels). The finding's audit record says which: `canary_would_execute` is true when the action would have run, and `action_block_reason` names the check that refused it. If someone comes home before the alert is prepared, there is no alert at all. If the dry run is on and can report nothing (the configured level is under 2, no action is allowed, or no plug is listed), a warning in the log says so at start-up.

Where the dry run differs from Sentinel acting:

- **Each plug is reported once per trip.** Nothing is switched, so the plug stays on, but once its alert with the dry-run line has gone out Sentinel leaves that plug alone until everyone has come home and left again, as it would a plug it had turned off. A plug whose state has changed since (turned off and on again, or lost and found again) is reported again once its cooldown has ended, and its pending prompt too (4 hours by default) when the same plugs of the room are reported together again, and so is one whose alert Sentinel dropped as a repeat of one sent in the last 30 minutes. The plug is held back only while the dry run can report: with the level under 2 (lowered by service, or a raised level that ran out), automatic actions stopped, or the dry run turned off, a plug still on is a standing alert like any other. A push that fails after Sentinel handed it to the notify service (a phone that cannot be reached) is not sent again: turn on the full-text record if you want a copy in Home Assistant. This is kept in memory: after a Home Assistant restart or a change to Sentinel's settings during the trip, the plug can be reported once more. An alert without the line (the action was refused) still comes back like any standing alert.
- **Those alerts skip LLM triage**, as they will when Sentinel acts, so with the dry run on you get them even if triage would have dropped them.
- **The emergency stop ends it.** With a configured level of 2 or 3, setting level 0 or 1 with `sentinel_set_autonomy_level` (0 for a quiet evening, say) [stops automatic actions](#autonomy-levels), and the dry-run lines with them, after the lowered level ends. Going from 3 to 2 stops nothing. Set level 2 or 3 with the service again (with the PIN, when the level-increase PIN is on) or change the configured level to get them back; `sensor.sentinel_health` shows `automatic_actions_stopped` meanwhile.
- **The line is in English, Czech or Simplified Chinese**, following Home Assistant's language; other languages get the English line.

The dry run, the allowed actions and the hourly limit are kept across Basic setup re-runs. A value edited by hand outside what the form offers is read as the form would store it.

---

## Pipeline Architecture

Each detection cycle runs through these stages in order:

1. **Snapshot** — builds an authoritative JSON representation of home state (entities, camera activity, derived context, and a `network` section describing Home Assistant's own security posture — see [Home Assistant & network security rules](#home-assistant--network-security)).
2. **Rules** — runs deterministic evaluation of all active static and dynamic rules against the snapshot.
3. **Triage** *(optional, autonomy ≥ 1)* — LLM pass that can suppress low-value alerts. Fails open: on error the finding is always notified.
4. **Notifier** — orchestrates mobile push and persistent HA notifications with snooze actions and per-area routing.
5. **Baseline** *(optional)* — background service writing rolling statistical summaries per entity; fires temporal anomaly findings.
6. **Discovery** *(optional)* — uses an LLM to suggest new rule candidates (advisory only; requires user approval).
7. **Audit** — persists findings and user action outcomes.

**Safety invariant:** Deterministic rules always detect. The LLM never mutates findings or executes actions. Triage may only suppress notification delivery; it cannot alter any finding field or gate execution, and it fails open.

**Admission control on edge deployments:** Sentinel LLM calls (triage, discovery, explain) defer when a chat turn or video model call is active, so the GPU is not contended during live interactions. Priority order: chat (highest) > video > Sentinel. Chat cancels in-flight Sentinel tasks on entry; video defers queued Sentinel tasks for its entire window. A Sentinel call also does not start within 30 s of a chat turn ending ([#866](https://github.com/goruck/home-generative-agent/issues/866)): a voice conversation is several turns with short gaps between them, and a call started in a gap would be cancelled by the next turn. Sentinel resumes once both foreground activities are idle and that grace period has passed; a deferred call is not retried, the finding is notified untriaged or without an explanation. The grace yields once Sentinel has been deferred for 300 s in a row (deferrals no more than 30 s apart, the `degraded` threshold), so chat turns arriving every few seconds, from an automation calling `conversation.process` for instance, cannot hold Sentinel off for good; that admission is logged as a WARNING, since the next turn can cancel the call, and the sensor does not turn `degraded` for it; an active chat turn still defers. Hours without a finding are not a deferral streak: a quiet house keeps its grace. The probe that checks a stalled model provider ([#828](https://github.com/goruck/home-generative-agent/issues/828)) is not sent while chat or video holds the GPU, and is tried again 10 s later rather than a minute later; the grace does not apply to it, since a stalled chat provider's turns fail at once and a user retrying it would otherwise hold its probe off for good. A probe that has been sent is not cancelled for chat or video, and a recovery recorded by another call lets it finish: cancelling a request on a runner that just recovered can wedge it again. `stalled_model_providers` on the health sensor counts the rounds skipped. Cloud providers (OpenAI, Gemini, Anthropic) are always admitted — they use remote inference. A **Sentinel Model** with servers of its own is exempt from all of this ([#877](https://github.com/goruck/home-generative-agent/issues/877)): when no server in its chain, fallbacks included, is one a Conversation, camera, summarization or embedding model or their fallbacks can reach, chat and video never defer or cancel it, and a probe to such a server is sent during chat. Any shared server, or one whose address is not known, keeps every gate. A server is its host name, so two instances on one machine share it. When deferrals by an active chat turn or video call persist for more than 300 s, the `sentinel_health` sensor transitions to `degraded` and a WARNING is logged.

Set `model_provider_uncontended: true` to bypass all local gates when the server has dedicated capacity: chat then no longer marks itself active, Sentinel calls are always admitted, the grace does not apply, and the stall probe is sent at once. Keep it `false` when one Ollama server serves both chat and Sentinel: a request Home Assistant cancels on Ollama can leave the runner wedged for minutes, and the cancellation cannot undo that (an Ollama matter, see #866), so the gates exist to keep Sentinel from starting calls that chat would have to cancel. The option has no form field: see [Global Options](configuration.md#global-options) for how to set it.

---

## Built-in Static Rules

These rules run on every detection cycle without any configuration or approval.

**Security / presence**

| Rule | Description |
|---|---|
| `unlocked_lock_at_night` | Exterior lock unlocked while it is night. A lock on a device whose GPS tracker places it away from home (a car's door lock while the car is out) is skipped. It still alerts when the car is parked at home, including in a zone inside the home zone such as a driveway, and when the tracker has no usable location. The location is taken as the vehicle integration reports it: a car whose cloud location still says away after it came home is skipped until the location catches up |
| `open_entry_while_away` | Door or window open while everyone is away. A person in a zone inside the home zone (a "Garden" or "Garage" zone centred inside it and no larger than it, which Home Assistant shows as their state instead of `home`) is home; a larger zone centred on the house, such as "Near Home", is away. That holds here and in every rule that asks whether anyone is home. A car's door, window or lid is skipped while its GPS tracker places the car away from home, as in `unlocked_lock_at_night` |
| `camera_entry_unsecured` | Camera activity detected near an unsecured entry point. Same-area entries detected automatically; cameras that overlook entries in a different area can be linked via `sentinel_camera_entry_links`. A car's door, window, lid or lock is not counted while its GPS tracker places the car away from home, as in `unlocked_lock_at_night` |
| `unknown_person_camera_no_home` | Face recognition reports an "Unknown Person" on any camera while no one is home. Fires only on a fresh sighting (within 10 minutes of the snapshot) and is suppressed when an enrolled person is recognized alongside the stranger (treated as an accompanied guest) |
| `unknown_person_camera_night_home` | Face recognition reports an "Unknown Person" on any camera at night while someone is home. Requires a snapshot summary; same freshness and accompanied-guest suppression as above |
| `alarm_disarmed_during_external_threat` | Security alarm disarmed while face recognition reports an "Unknown Person" on a camera. Same freshness and accompanied-guest suppression as the unknown-person rules |

> **These three rules require face recognition.** They fire only on a positive `"Unknown Person"` label from the face-recognition pipeline. Without a configured face service they never fire — use the `motion_detected_*` discovery templates for motion-based intrusion alerts instead. Since it is impossible to tell that from the logs or the health sensor (the rules simply never match), Sentinel raises a repair issue under **Settings → System → Repairs** naming the inert rules whenever it is enabled and the face pipeline is not actually producing labels. That covers three states that look healthy from the options page, and the notice names which one you are in and gives that state's fix: face recognition off; face recognition on with no database for the person gallery; and face recognition on with the video analyzer disabled, since `recognize_faces` only ever runs from the analyzer. When more than one applies it reports the most fundamental, so the fix it offers is never one that leaves the notice standing. It does **not** detect a face service that is configured but unreachable — that one at least logs a warning. The notice clears on the next reload once the pipeline works, when Sentinel is turned off, and when the entry is unloaded. Two deliberate limitations to know about: a person whose face is never captured (mask, hood, back to camera) produces `"Indeterminate"` and does not fire these rules; and the accompanied-guest suppression works on the analyzed event's identity list as a whole, so a resident recognized anywhere in the same clip window as the stranger suppresses the alert (this is what keeps recognition flapping on a single person — issue #543 — from raising false stranger alerts).

**Appliances / sensors**

| Rule | Description |
|---|---|
| `appliance_power_duration` | Appliance observed drawing at or above `sentinel_appliance_power_threshold_w` (default 100 W) continuously for at least `sentinel_appliance_duration_min` (default 60 min), measured from when the sensor was first seen above the threshold (e.g. *"Washer drew about 296 W for 633 min, above the 60 min threshold. Check it."*). Both thresholds are configurable in the Sentinel subentry (Advanced setup). Readings are normalized to watts from any HA power unit (W, kW, MW, GW, TW, mW, BTU/h), matching unit strings case-insensitively where unambiguous (`mW` vs `MW` must match exact-case); power sensors reporting a non-power unit (e.g. VA) are skipped rather than compared raw, with a once-per-unit debug log. |
| `plug_on_while_away` | Smart plugs on your list (`sentinel_away_plugs`) are still on once everyone has been away for `sentinel_away_plug_delay_min` (default 10 minutes), e.g. *"Drier, Iron are still on and everyone has been away at least 25 min."* Off by default: the list is empty until you pick plugs in Sentinel's Advanced setup, and nothing off the list is ever reported. The listed plugs that are on in one area go in one alert, routed like any alert for that area (see `sentinel_area_notify_map`); plugs in other areas get their own alerts at the same time, since this rule is held by each plug's own cooldown rather than the type cooldown. A plug that comes on later in the same trip is a new alert unless its own cooldown holds it. "Everyone away" needs at least one `person` entity, each known to be away from home (a zone elsewhere, such as `work`, is away; a zone inside the home zone, such as a garden, is home). A trip ends when someone is home, even if they leave again before Sentinel's next run looks; a person who is `unknown` or `unavailable` only pauses it, so a tracker blip does not start a new trip and a new alert. A home with no person entities never counts as empty, and the log says so once. The time away is counted from when the last person left; after a Home Assistant restart that is the restart time, which is why the alert says "at least". Sentinel runs when a listed plug turns on and when the wait ends, not only at its next poll. A plug excluded for this rule is left out of the alert. A plug alert always gets its own push: it is never folded into another alert from the same room, such as an open door. This is the first rule that names an action of its own (turn those plugs off), which Sentinel will be able to run by itself once automatic actions are available ([#789](https://github.com/goruck/home-generative-agent/issues/789)). Until then the [dry run](#dry-run-of-automatic-actions) can say in the alert that it would have turned them off; nothing is switched. |

**Cameras**

| Rule | Description |
|---|---|
| `vehicle_detected_near_camera_home` | Vehicle detected on any monitored camera while residents are home |
| `pet_detected_at_night_no_occupancy` | Pet detected on any monitored camera at night while no residents are home (informational; no suggested action). Fires on a sighting at most 10 minutes old, so it needs a poll or an event wake-up within that window: a camera whose image entity is excluded from the unknown-person rules gets no wake-up and is seen only at the Sentinel interval. The push is fixed text naming the animal and the camera, never a person, and no model explanation is written for it. A camera on which face recognition saw an enrolled person is skipped: someone is home, whatever presence says |
| `camera_missing_snapshot_night_home` | Any monitored camera (with active motion sensors) has no snapshot summary at night while the home is occupied |

**Devices**

| Rule | Description |
|---|---|
| `phone_battery_low_at_night_home` | Any phone battery sensor below 20% at night while someone is home |

**Home Assistant & network security**

These rules audit Home Assistant's own attack surface, the configuration of the home's radio networks, whether the router accepts UPnP, and, when a router integration is set up, the devices on the network — every fact comes from Home Assistant's auth store, registries, config flows, runtime settings, its SSDP discovery cache, the Zigbee, Z-Wave, Bluetooth, and UPnP/IGD integrations it already runs, and the `device_tracker` entities of whatever router integration you have (FRITZ!Box, UniFi, eero, ASUSWRT, Nmap, …: any tracker that reports `source_type: router` counts). With the community eero integration the audit also reads the integration's own in-memory client list and settings (a *runtime adapter*, `snapshot/eero.py`): every client eero knows appears within one eero poll whether or not it has a device tracker, and UPnP, WPA3, guest network, IPv6, dynamic DNS, advanced security, and ad blocking come from the same read; its public-IP sensor and threat counter are read as entities. A home with several eero networks is judged across them: a setting that weakens the home counts when any network has it on, a protection only when every network has it. The read touches an explicit allowlist of the integration's attributes and never its passwords or Thread keys; if it fails (the integration's objects changed), the audit falls back to eero's device trackers and says so in its notes. Other routers' settings follow. They implement the [network security and privacy audit plan](network-security-plan.md) through its radio step ([radio plan](network-security-radio-plan.md)), the UPnP/IGD adapter, and the router client adapters; the router settings checks (guest network left on unused, WPA3 off, threat blocking off, dynamic DNS on) read those settings; port-forward and VLAN checks follow with the routers that expose them. Nothing here scans the network.

| Rule | Severity | Description |
|---|---|---|
| `ha_sensitive_entity_exposed_without_pin` | high | A lock, alarm panel, or door/gate/garage cover is exposed to a voice assistant, or a group holding one is (a cover group or lock group helper, or a Zigbee or MQTT group whose member list Home Assistant writes, nested to any depth): opening `cover.all_covers` opens the garage door in it, and the finding names what the group holds. An old-style `group.*` is not followed, since a voice assistant drives it through `homeassistant.turn_on`, which skips covers and locks, and an `entity_id` attribute published by anything else is not a group. A cover counts by any device class or name Home Assistant knows for it, so a garage opener shown as a blind, or aliased "Garage Door", still counts, and a disabled entity never does. A group whose members cannot all be read is reported with the members that could be, and the audit report names the groups it could not read in full. The relay a door, gate, garage cover or a lock is driven through counts too, and the finding names what it moves (`switch.garage_relay moves cover.garage`): the switch under a switch-as-cover or switch-as-lock wrapper (even a disabled wrapper, since disabling it does not disconnect the relay), the members of a switch group it is, any group that turns them on (a group helper or Zigbee or MQTT group in their domain, or an old-style `group.*`, since `homeassistant.turn_on` turns a switch on), another wrapper of the same switch and the groups turning it on, and the switch, button or script a template cover's or lock's actions drive ([#898](https://github.com/goruck/home-generative-agent/issues/898)). A light or media player a template's action also turns on is not a relay, an entity that only names the relay in an attribute is not a group, an old-style group is no way to a button (it cannot press one), a disabled group is no way to anything, and an entity not set up yet is not taken for a relay; the Critical Action PIN still holds all of these, since it fails closed. A switch_as_x entry or a template's actions that cannot be read are named in the audit report's notes, since the relays under them are not checked. Known limits of the relay check: a switch or script a template cover's close or stop action uses is still reported as moving it; a relay modelled as a light (some Shelly and ESPHome relays) or an `input_boolean` a template's action turns on is not reported, since lights and helpers a template also turns on are its side effects far more often; a target a template's action reaches through another entity's `entity_id` attribute is counted; a template lock that unlocks through another template lock is reported with every relay the inner lock uses, the locking one too; and a template whose action presses a button is followed into the automations the button starts, but one of those it cannot read is not named in the audit report's notes. A relay is left out when it is excluded or when everything it moves is, and a group that holds one door and drives another stays until both are excluded. An exclusion removes that entity's exposure from the finding and leaves the rest. A group reported for what it holds is left out when it is excluded or when every sensitive member it holds is, and one with some excluded members names only the rest. A group that is sensitive by itself (a lock group, or a cover group classed or named as a door, gate or garage) counts by its own id, and so does a group whose members could not all be read (also one holding a member that is not loaded or could not be read, or holding such a group), since it may hold one the audit could not see: exclude the group itself to leave it out. For Assist the finding is suppressed only while the [Critical Action PIN](configuration.md#critical-action-pin) is enforceable **and** every Assist pipeline uses this integration's conversation agent: the exposure list is shared by all agents, and a pipeline on Home Assistant's built-in agent or another LLM integration can unlock an exposed lock with no PIN, so such pipelines are named in the finding. Exposure to Alexa or Google Assistant is always reported, because those reach Home Assistant through the cloud integration and never see the PIN. Default exposure counts (a cover Assist exposes by default is exposed). |
| `ha_new_admin_or_token` | high | A new administrator account or a new long-lived access token, compared against a persistent inventory — see below. The inventory is updated only after the alert was delivered, so a change whose alert was snoozed, in quiet hours, or suppressed by triage is reported again on a later run instead of being silently baselined. |
| `ha_long_lived_token_stale` | low | A long-lived access token created more than `sentinel_ha_token_stale_days` ago (default 90). Home Assistant records token use only on the refresh exchange, which a long-lived token performs once at creation, so age is the only fact available; the finding says so and suggests rotating old tokens. |
| `ha_failed_logins` | medium | Home Assistant's own *Login attempt failed* notification is present. |
| `ha_cloud_remote_ui_enabled` | low | Home Assistant Cloud remote access is on and the instance is logged in, so everything else on this list is reachable from the internet. Informational. |
| `ha_addon_exposed_port` | medium / high | A running Supervisor add-on maps a container port onto the host. High for shell, file-share, and database add-ons (SSH, Samba, MariaDB, PostgreSQL, InfluxDB, …). An add-on whose details the Supervisor has not reported yet is skipped and named in the snapshot notes rather than assumed safe. HA OS and Supervised only. |
| `ha_addon_unprotected` | high | A running add-on has protection mode off (full host access). HA OS and Supervised only. |
| `ha_webhook_automation_public` | medium / high | An automation has a webhook trigger that is not local-only. High when one of its actions matches a critical-action rule (unlock, open a door or garage). |
| `ha_trusted_networks_bypass_login` | medium | The trusted-networks auth provider has `allow_bypass_login` set. |
| `ha_http_proxy_misconfigured` | medium / low | IP banning after failed logins cannot block anyone: medium when `ip_ban_enabled: false`, low for Home Assistant's shipped default (banning on but no `login_attempts_threshold`, so a ban never triggers). Home Assistant already refuses `use_x_forwarded_for` without `trusted_proxies`, so that pairing is not re-checked. |
| `security_device_unavailable` | high | A lock, alarm panel, or camera has been `unavailable` for `sentinel_network_offline_device_min` (default 30) minutes. |
| `network_unconfigured_discovered_device` | low / medium | Home Assistant discovered a device via SSDP, Zeroconf, DHCP, or HomeKit that nobody configured or ignored. Medium while the home is empty and the handler is a camera or recorder integration. |
| `network_router_update_pending` | medium | An `update` entity owned by a router integration (FRITZ!Box, UniFi, eero, ASUSWRT, Omada, Keenetic, MikroTik, NETGEAR, Freebox, UPnP) is in state `on`. |
| `network_upnp_enabled` | medium | The router advertises UPnP (an Internet Gateway Device), which lets any device on the LAN open ports to the internet without asking unless the router restricts it. Evidence, strongest first: the advertisement in Home Assistant's SSDP discovery cache (every install listens for these; the discovery itself is the proof), the core [UPnP/IGD integration](https://www.home-assistant.io/integrations/upnp) set up with live entities, or — only when the cache cannot be read — a UPnP/IGD discovery waiting under Settings → Devices & services (Home Assistant keeps such a flow after the gateway silently disappears, so it is not current evidence on its own). The absence of all three is **not** read as "UPnP is off" — Home Assistant may be on another network segment — so the check is then listed as not run, with that reason. With the integration's port-mapping count sensor enabled (it is off by default), the finding also says how many mappings are open. Known limits: a router that serves IGD read-only (some FRITZ!Box models with "allow changes via UPnP" off) still advertises and is still reported, and a cached advertisement can outlive a UPnP switch-off by up to its advertised lifetime (typically 30 minutes) until the next SSDP packet refreshes the cache. |
| `network_public_ip_changed` | low | The home's public IP address, from the UPnP/IGD integration's external IP sensor, differs from the previous Sentinel run. Informational: dynamic DNS, a VPN endpoint, or a port forward you reach by address may need updating. The address is HMAC-pseudonymized before it enters the snapshot; the finding carries the pseudonym, never the address. |
| `network_upnp_port_mapping_added` | medium | The router's UPnP port-mapping count (the integration's port-mapping count sensor, disabled by default) is higher than on the previous run: a device asked the router to make it reachable from the internet. Names the new total; the router's own UPnP page shows which device. |
| `radio_new_device_joined` | low / medium / high | A Zigbee, Z-Wave, Bluetooth, or Matter device appeared in the device registry since the last run, compared against the device inventory (see below). Medium while nobody is home or at night; high when a new device is a lock, alarm panel, camera, or entry cover and nobody is home. Alerts once per device; the push carries a **Trust device** button when it names one device (one tap trusts every device the finding carries and a push shows 220 characters, so a finding naming several devices has no primary button and its notification ends with a line pointing at the `sentinel_trust_network_device` service). |
| `network_unknown_device_joined` | low / medium / high | A client your router reports (a `device_tracker` with `source_type: router`) that the device inventory had not recorded is connected. Needs a router integration. High while nobody is home or at night, medium otherwise; low when every new client is a rotated random address on a device whose name a trusted row already carries (phones do this per network). A client is reported once it has been in the inventory for `sentinel_network_unknown_device_grace_min` (default 5) minutes, whether or not it is still connected: a device that came and went is exactly what you want to hear about, so it is named with "not connected now" rather than skipped; a client whose MAC belongs to a Home Assistant device that an integration providing no device trackers set up (a Shelly plug, a printer; never a router integration, listed or not) is recorded as trusted without an alert, even when that integration finishes setting up after the client was first seen. Alerts once per client; the push carries a **Trust device** button when it names one client (several clients: no primary button, and the notification ends with a line pointing at the `sentinel_trust_network_device` service), and the tracker entity is the triggering entity so per-rule exclusions and snoozes work. The summary names the device as Home Assistant names its device (falling back to the tracker's name); a client whose only name is its address, or that has no name, is named by manufacturer and pseudonymized key ("device 3fa2c1b0"), and the DHCP hostname is never used, since it could not be redacted from free text; manufacturer, connection type, and LAN address follow when known. Known limits: the grace period counts from the router's first sighting, not from continuous connection. With the community eero integration the client list is read from the integration itself, so a device that joins is seen within one eero poll (about two minutes) even though eero creates its tracker only on a reload; a client without a tracker cannot be targeted by per-entity exclusions or snoozes, and the Trust button and trust service work by inventory key. FRITZ!Box and UniFi add trackers for new clients as they appear. |
| `network_guest_client_present` | medium | A device on the guest Wi-Fi that the device inventory holds as *not trusted* is connected while nobody is home. "Nobody is home" means every tracked `person` is positively away: an install without person entities is never treated as empty, a person whose trackers report `unknown` or `unavailable` (a presence outage) makes the answer "not sure" and the rule stays quiet, a person with no trackers at all is ignored, and night is deliberately not a trigger (the night flag follows the sun, so it would fire on a winter dinner guest; a guest while someone is home is what the network is for). Devices you parked on the guest network on purpose were trusted when the inventory was established, and a visitor's phone stops being reported once you tap **Trust device** or call the trust service, so what remains is a device that was announced when it joined, was never vouched for, and keeps coming back: a neighbour with the guest password, or a device left behind. A client whose MAC belongs to a Home Assistant device another integration set up is skipped as known. A rotated random address whose name a trusted row already carries is still reported, marked "its name matches a device you trust": the name is whatever the device advertises, so it is a hint and never a pass. The **Trust device** button is offered only when the finding names one device, as for every trust finding; with several devices, use the `sentinel_trust_network_device` service: pick named devices in its device picker, and for a client shown only as "device <key>" enter `router:<key>` (the full list comes from `sentinel_get_network_inventory`). Two accepted limits: the one-alert-a-day floor is per rule, so a second untrusted guest that comes and goes within a day of an alert about another is not reported by this rule (it was announced by `network_unknown_device_joined` when it first joined); and a device that changes its address more often than daily never becomes a day old here, and is covered by the unknown-device alert each new address raises. A client first seen less than a day ago is left to `network_unknown_device_joined`, so one arrival never pushes twice; after that day it is judged here even if that alert never went out (an exclusion on the other rule does not hide it from this one). At most one alert a day (the standing-condition cooldown floor); the tracker entity, when the client has one, is the triggering entity so per-rule exclusions and snoozes work. Needs a router integration that says which clients are on the guest network (eero's own client list today; UniFi trackers carry the flag as well). The flag is taken only from the source that reports the client's current connection, never carried over from an older one; connected clients from a source without the flag (a second router integration) are counted in the audit's notes as not checked. |
| `network_client_usage_anomaly` | low / medium | A connected device has moved far more data today than it usually has by this hour: its upload (medium) or download (low) so far today exceeds its own hourly baseline by 300% and by at least 250 MB, so an idle device going from 3 MB to 30 MB is never news and a TV going from 800 MB to 3 GB is. Needs a router integration that reports each device's traffic for the day (eero: in the integration's options, under Activity, select **Data Usage (Day)** for clients; one extra API call per poll. The eero flow shows the clients dropdown on its Activity step only when at least one client is named in the Wired or Wireless clients picker of the step before, so with the "exclude, none listed" setup that tracks everyone, add one client to the picker first; that device only loses its tracker entity, Sentinel still sees it through eero's own data) and baseline collection turned on: the engine hands the section's `network.client.<key>.*` counters to the baseline updater every cycle, the updater stores them at its own interval keyed by the pseudonymized client key (no address is ever stored), and the rule is listed as not run, with the reason, until at least one reporting device has `sentinel_baseline_min_samples` samples for this hour or the next ("usual" is the larger of the two, what the device had typically moved by the end of this hour, so a transfer that always lands late in the hour is learned), and the audit notes how many reporting devices are not covered yet. One finding per device and direction, named like the other client alerts, with a one-day cooldown on that device rather than on the rule, so one device's alert never hides another's and a device that goes from downloading to uploading is a new finding. |
| `network_guest_network_idle` | low | The guest Wi-Fi is on and no guest has been connected for `sentinel_network_guest_idle_days` (default 7) days. Needs a router integration that reports the guest network and its connected guests (eero today). The idle clock is remembered between runs, to the day, and restarts whenever a guest connects or the network is turned off. It advances only on a fresh reading of the guest network and its guest count from one source: a run without one leaves the clock alone, and more than two days without any reading (the router integration removed, Home Assistant down) restarts it, since time nobody watched is not idle time. On the first run it only starts the clock, so the check is listed as not run until there is something to measure from. An on-demand audit reads the clock but never advances it. |
| `network_wpa3_disabled` | low | WPA3 is turned off at the router. Advisory: older devices may need WPA2, so this is a nudge with a Snooze Always button, not an alarm. |
| `network_protection_disabled` | medium | The router's malware and threat blocking (eero's advanced security) is turned off; the summary adds when ad blocking is off as well. Audited per network and only where eero Plus is active, and withdrawn altogether when Plus is known to be off, so nobody is told to turn on something they cannot. Ad blocking alone being off is not a finding. |
| `network_ddns_enabled` | low | Dynamic DNS is on, so the home can be found from the internet by a fixed name. Informational: keep it if you use it for remote access or a VPN, otherwise turn it off. eero Plus only. |
| `zwave_insecure_security_class` | high / low | A Z-Wave lock, alarm panel, or door/gate/garage cover was included with legacy S0 security or none (high), or any other Z-Wave device still uses S0 (low). Devices without security that are not security devices are not reported: most sensors run that way on purpose. The fix is to exclude and re-include the device with S2. Needs Z-Wave JS loaded and connected; with more than one controller, all of them, so a disconnected stick is reported as a check not run rather than a clean result. |
| `zigbee_permit_join_open` | medium / high | Zigbee2MQTT's permit join is on, so any Zigbee device in range can join. High while nobody is home. The engine wakes on the bridge switch turning on (matched by its registry unique id on the event itself, so a newly added bridge is covered), because a Zigbee2MQTT join window closes within 254 seconds. **ZHA is not covered:** on Home Assistant 2026.9 ZHA's radio library opens the join window without recording it anywhere Home Assistant can read, so this check is listed as not run on a ZHA-only home. |
| `zwave_inclusion_active` | medium / high | The Z-Wave JS controller is including devices (SmartStart listening does not count). High while nobody is home. Observed only when a Sentinel run lands inside the inclusion window: the integration exposes no entity to wake on. |
| `radio_coordinator_update_pending` | medium | A firmware update is waiting for a Zigbee or Z-Wave coordinator, a Home Assistant Connect ZBT-1/ZBT-2 or Yellow radio, a Zigbee2MQTT bridge, or a Bluetooth proxy (an ESPHome or Shelly device acting as a remote Bluetooth scanner, identified from the Bluetooth integration's scanner entry). An update entity that is `unavailable` does not count as "nothing pending". |

How this family differs from the other static rules:

- **One finding per rule per cycle.** Sentinel keys its type cooldown on the finding type, so a rule that emitted one finding per item would have every item after the first suppressed. These rules therefore aggregate: "3 add-ons listening on host ports: Terminal & SSH (22), Mosquitto (1883), …" is one notification listing everything, and the finding's identity is the set of items, so a new item produces a new finding. Per-entity exclusions still apply item by item for the rules that name entities (`security_device_unavailable`, `ha_webhook_automation_public`, `network_router_update_pending`, `zigbee_permit_join_open`, `radio_coordinator_update_pending`). Findings from this family are never merged into compound findings with live events.
- **Capability gating.** Each rule declares the snapshot facts it needs. When an install cannot provide one (no Supervisor on a Container install, no cloud integration, an auth read that failed on a new Home Assistant version), the rule is skipped rather than guessed, and the `inactive_rules` attribute of the [health sensor](#health-sensor) lists it with the missing capability path. A missing capability never produces a finding.
- **Auth inventory.** The auth-change rule compares against a small persistent store (`.storage/home_generative_agent_sentinel_auth_inventory`, written private) holding user ids, admin flags, token ids, client names, and HMAC-pseudonymized last-used addresses. It never holds token values, user names, or raw IPs. The first run records everything as known and posts one *Sentinel auth inventory established* notification instead of alerting on every pre-existing token; restarts do not re-bootstrap. The notification is posted only once the store has actually been written; a failed write is retried on the next cycle. The admin-only `home_generative_agent.sentinel_reset_auth_inventory` service clears it (the reset is logged with the caller's user id), and deleting the Sentinel subentry deletes it together with the pseudonymization salt once the engine has stopped.
- **Device inventory.** `radio_new_device_joined` and `network_unknown_device_joined` compare against `.storage/home_generative_agent_sentinel_network_inventory` (written private), which holds each paired radio device's device registry id, integration, name, manufacturer, model, first and last seen, and trust flag — never an IEEE address, node id, or MAC — and, once a router integration is set up, each router client under the `router` source keyed by a per-install pseudonym of its MAC (its HMAC, see `sentinel/pseudonymizer.py`), with the tracker's name, manufacturer, and Home Assistant device when the MAC joins one; never the MAC, IP address, or DHCP hostname. The router source bootstraps like a radio protocol: the clients the router knows at that moment are recorded as trusted with one notification, and every client first seen after that alerts once. Only the sources a run actually read are reconciled, so a run without router data leaves the router rows alone (and vice versa); a router client the run did not see is kept for 30 days from its last sighting before its row goes, because every router integration shares the `router` source and one reloading must not turn its clients into new devices. A tracker whose name is an address (some routers name unresolved clients that way) is stored and shown as `[mac]` / `[lan ip]`. Each protocol is recorded silently the first time it is present, with one *Sentinel device inventory established* notification per protocol, so upgrading, or adding a Z-Wave stick next month, does not alert on devices you already had; every device paired after that alerts once. A new device is recorded straight away as untrusted, with its alert owed: a cooldown or quiet hours postpone the alert to a later run, which still comes if the device leaves meanwhile, while delivery, a snooze, triage, or a policy block settle it, so a snoozed rule never leaves devices out of the inventory. Trusting a device settles its alert too. A row is deleted when its device leaves the registry, and nothing is changed on a run whose device-registry read failed. A protocol counts as present once its integration (ZHA, Z-Wave JS, Matter, or the Bluetooth adapter) has finished setting up, so a first ZHA setup does not report the devices it creates as new. **Trust device** on the push (offered only when the push names a single device, and a tap that would trust more than one is refused), or the admin-only `sentinel_trust_network_device` / `sentinel_untrust_network_device` services, record whether you recognize a device; the on-demand audit reports trusted and untrusted counts. `sentinel_get_network_inventory` lists it, and the admin-only `sentinel_reset_network_inventory` clears it (logged with the caller). The same file holds the UPnP change checks' baseline (see below). Deleting the Sentinel subentry deletes it. Radio checks cover configuration only: attacks on the radio itself (key sniffing during a join, S0 downgrade, jamming, replay) need RF monitoring Home Assistant does not do.
- **One alert per day for standing conditions.** A stale token or an exposed add-on port does not change from one cycle to the next, so these rules carry a 24-hour cooldown floor (`SENTINEL_POSTURE_RULE_COOLDOWN_MINUTES`) that overrides a shorter `sentinel_cooldown_minutes`. `security_device_unavailable`, `ha_new_admin_or_token`, `radio_new_device_joined`, `network_unknown_device_joined`, `zigbee_permit_join_open`, `zwave_inclusion_active`, `network_public_ip_changed`, and `network_upnp_port_mapping_added` are event-like and use the normal cooldowns.
- **Change checks remember the previous run.** `network_public_ip_changed` and `network_upnp_port_mapping_added` compare against the pseudonymized public IP and the port-mapping count the engine kept from its previous run, together with the sensor each was read from, so a value from one gateway is never compared with another's (double-NAT homes have two). That memory is stored in the device inventory file (see above), so a mapping opened or an address change that happens across a Home Assistant restart is still seen; on the very first run, and whenever the sensor providing the value changes, both checks are listed as not run ("needs a previous Sentinel run to compare with") rather than guessed. Like the auth and device inventories, a change whose alert a cooldown or quiet hours held back keeps the old value, so it is reported once the alert can go out; a snooze settles it. A gateway reporting `0.0.0.0` (WAN down) is read as "no address", not as a change. The port-mapping check is a count: a router reboot that clears the table and the same apps re-registering afterwards reads as new mappings, and a mapping added while another expires in the same interval is invisible. The same memory holds when a guest was last connected to the guest Wi-Fi, which `network_guest_network_idle` counts from.
- **Deterministic copy.** Every finding carries a `summary` sentence with the exact facts (which token, which port, how many minutes), and the notifier renders it as the mobile and persistent text even when the LLM explainer or a response language is configured, the same rule that protects the alarm-disarmed copy; because that prose could never reach a notification, the engine does not call the explainer for these rules at all. Names that come from untrusted places (mDNS advertisements, add-on titles, token client names) are stripped of control characters and capped before they reach a notification. The summary and the changing figures are display-only and do not affect the anomaly id, so snooze state survives a changing count.
- **No address reaches a model.** Everything Sentinel and the audit tool show an LLM passes a redaction gate (`sentinel/redaction.py`) first: a finding's evidence and the rendered prompt before the explainer, the triage prompt, the reduced discovery snapshot and its prompt, and the `audit_home_security` tool's output (redacted before it is clipped). Dict keys that hold an address (`mac`, `ip`, `ieee`, …) are dropped wherever they occur, a client's hostname is replaced by its manufacturer plus pseudonymized key, every MAC, Bluetooth, or IEEE address embedded in free text becomes `[mac]` (separated or bare, so `Sonos-7828CA123456` loses its address; a run bounded by underscores inside an entity id is kept so the model can still name the entity), an IP becomes `[lan ip]` or `[public ip]` (the subnet class is kept because a forward to a LAN host and a token used from a public address read differently), and a name under a local suffix (`nas.local`, `printer.home.arpa`, `router.lan`) becomes `[hostname]`. Names advertised on the LAN that carry no address (discovery titles, gateway names) still reach the model, labelled as data, per the audit tool's design; a four-part firmware version is read as an address. The gate runs before any router adapter exists to fill the client list, so no adapter can leak an address by construction; notifications and the `run_network_audit` service response are for you, not a model, and keep the real values.
- **Master switch.** `sentinel_network_enabled` (default on) turns the snapshot section and this whole family off; the rules then show as inactive on the health sensor.
- **On demand.** The chat agent's `audit_home_security` tool and the `home_generative_agent.run_network_audit` service run this family right now, on a fresh snapshot, and return the findings by severity together with the checks that could not run and why (which integration or install type would provide the missing fact). Ask "is my home secure?" and the agent calls the tool, reports each finding's summary, and names the checks it could not run rather than claiming they passed. **Keeping the details out of the chat model:** by default the tool hands the conversation model each finding's summary (redacted of addresses, but still naming devices, add-ons, tokens, and automations). Turn off `sentinel_network_audit_share_details` and the model instead gets a deterministic digest: the counts, each finding's severity, rule id, and fixed title ("UPnP enabled on router"), the checks that ran, the static reasons others could not, and the inventory counts. Nothing in the digest is copied from the home, and no model writes any part of it, so the guarantee does not depend on how an LLM phrases things. When a signed-in administrator asks, the full report, names included, is posted as a persistent notification ("Security audit report", replaced on each audit), and the agent is told to point you there instead of guessing. When anyone else asks (a voice satellite, which carries no user, or a non-admin account) nothing is posted, so a guest can neither publish nor overwrite the report; the agent says an administrator can get the details from the app or the service. Persistent notifications are visible to every signed-in Home Assistant user, as the alerts Sentinel already posts there are. If the report carries notes about checks that ran on incomplete data, the digest gives their number and tells the model not to call the home fully checked. **Limit:** the option governs audits from the moment it is off. A conversation in which an audit already returned details keeps them in its memory and keeps sending them to the chat model, so start a new conversation after turning it off. The `run_network_audit` service always returns the full report. Use this when your conversation model runs in the cloud, or when guests can reach a voice satellite. The on-demand run is read-only: it sends no alert (the only notification it can cause is the report above, in digest mode), writes no audit row, charges no cooldown, calls no explainer, and does not commit the auth inventory, so a new admin or token seen here is still alerted by the next scheduled run. It waits for a detection cycle in progress rather than interleaving with it, and concurrent requests run one at a time. The tool, its retrieval entry, and the system-prompt instruction exist only while Sentinel runs with this audit on; with it off the agent is not told about a tool it cannot be given. A rule whose evaluation raises is listed under `checks_not_run` with that reason and, for the scheduled cycle, under the health sensor's `failed_rules` attribute, so a broken rule is never counted as active. The tool caps what it hands the model (summary length, entity lists, notes) and labels every device, add-on, token, and automation name as data, not instructions, and redacts every MAC, IP, and hostname from what the conversation model sees (`[mac]`, `[lan ip]`, `[public ip]`); the service response is uncapped and unredacted. Because it bypasses the 24-hour floor, a standing finding that was notified yesterday is still listed today. Facts come from Home Assistant alone; nothing is scanned.
- **Setting up eero.** The [eero integration](https://github.com/schmittx/home-assistant-eero) (HACS) has three settings that decide what Sentinel can see, and two of them are easy to get wrong. (1) *Client filter.* On its **Select network resources** step, leave the Wired clients and Wireless clients pickers empty with **Exclude selected** so every client is tracked; the default (**Include selected** with nothing listed) tracks no clients and Sentinel reports the clients capability as missing. (2) *Per-device traffic for `network_client_usage_anomaly`.* On the **Activity** step that follows, select **Data Usage (Day)** for clients. The eero flow shows that clients dropdown only when at least one client is named in the clients picker of the previous step, so with the empty-picker setup above you must add one client to the picker first. **That client is then excluded from eero's entities** (no `device_tracker`, no rate, signal, or usage sensor, no Home Assistant device) but **Sentinel still sees it**: it reads eero's full client list and per-device traffic directly from the integration's data, not from its entities. The device stays in the inventory and is judged by every client rule; the only loss is that a per-rule entity exclusion or an entity snooze cannot target it, since it has no entity (the Trust button and the trust services work, they use the inventory key). Pick a device you never need in Home Assistant. (3) *Reload.* eero creates client entities only when it loads, so a device that joins later gets no tracker until the integration is reloaded; Sentinel does not depend on that (it reads the client list on every run), but eero's own per-client entities do. Also note that the sensors eero creates per client are not baselined as entities (see *Baseline Collection*): their figures reach the baselines as network counters, so enabling the Activity option does not produce a "Baseline established" notice per device. **Known eero bug (1.8.1, reported as [schmittx/home-assistant-eero#178](https://github.com/schmittx/home-assistant-eero/issues/178)):** with the Activity option on, eero's per-client *Data Usage Day* sensor raises `TypeError: unsupported operand type(s) for +: 'NoneType' and 'NoneType'` on every poll for each client that has no entry in eero's daily activity list (a device that moved no data today), which fills the Home Assistant log with a traceback per such device every two minutes. It is cosmetic, and Sentinel is unaffected: it reads the activity data from the integration's coordinator, not from those sensors. To silence it, disable the `sensor.*_data_usage_day` entities (Settings → Entities, search `data_usage_day`); the coordinator keeps fetching the data and Sentinel keeps reading it. A second eero bug ([#147](https://github.com/schmittx/home-assistant-eero/issues/147), [#175](https://github.com/schmittx/home-assistant-eero/issues/175), fix pending in [#148](https://github.com/schmittx/home-assistant-eero/pull/148)) logs `AttributeError: 'EeroNetwork' object has no attribute 'connected'` (or `ip`, `signal`, `paused`) on every poll for a client whose id has left eero's device list, typically a phone whose private Wi-Fi address rotated: reload the integration to clear it, and turn off the phone's private address for your home network to stop it recurring. Sentinel is unaffected; it treats the rotated address as a known device.

Static rules are registered automatically at startup. They cannot be deactivated through the proposal flow.

### Per-entity rule exclusions

Exclusions stop specific entities from tripping Sentinel, without silencing a rule for everything else. Two fields in the Sentinel subentry (Advanced setup) write to the same stored map:

- **Exclude entities from all Sentinel rules** — an entity picker, and the field most people want. Whatever you pick is excluded from *every* rule. This is the place for a phantom entry point such as an ESPHome touch panel's template lock that only mirrors a real lock elsewhere.
- **Advanced: per-rule entity exclusions** — a JSON field for the two things the picker cannot express: excluding an entity from one named rule only, and glob patterns such as `camera.map_*`.

The stored representation is one JSON object mapping an anomaly type to a list of entity IDs or glob patterns (`*` and `?` wildcards only), with the key `"*"` meaning every rule. The form just splits that map across the two fields on render — literal all-rules entity IDs into the picker, everything else into the JSON field — and recombines it on save, so the examples below remain accurate for hand-edited storage and you can still type a `"*"` key yourself (its literal entity IDs simply move into the picker next time you open the form):

```json
{
  "appliance_power_duration": ["sensor.living_room_ac_power", "sensor.bedroom_ac_power"],
  "camera_entry_unsecured": ["camera.map_*"],
  "*": ["sensor.test_bench_power"]
}
```

Exclusions are applied generically by the engine to every finding source — built-in static rules, approved dynamic rules, and baseline deviations — before correlation and dispatch. A finding is dropped when any of its triggering entities matches an entry (exact ID or glob) for its type. This is the supported way to stop, for example, HVAC power sensors from tripping `appliance_power_duration` during long compressor runs while keeping the rule active for ovens, irons, and other appliances.

**Heating and cooling context:** A heat pump drawing 3 kW on a freezing day while the thermostat calls for heat is expected, not an anomaly. An `appliance_power_duration` finding, or a `baseline_deviation` / `time_of_day_anomaly` finding on a power sensor reading above normal, is explained when the sensor is a heating or cooling load and one of its thermostats is calling ([#922](https://github.com/goruck/home-generative-agent/issues/922)):

- **Which loads count:** a power sensor on the same Home Assistant device as a `climate` entity (it follows that device's thermostats only, and explains nothing while they are missing), or one whose entity ID or name says heat pump, HVAC, furnace, boiler, air conditioner/conditioning, aircon, mini split or air handler (it follows every thermostat, for the direction the equipment runs: an air conditioner only by cooling, a furnace or boiler only by heating). On either path, a load named for water heating (water heater, hot water, immersion, DHW, tank, cylinder), refrigeration (fridge, freezer, wine cooler), a pool, spa, hot tub, sauna or terrarium, or a dryer never counts, and a thermostat named for those explains nothing: they run on their own schedule. Names are matched in English, singular or plural, with or without a space ("heatpump", "hotwater"). Area is not used, so a freezer in the room with a heater is never explained by the heater. A whole-home meter or a generically named smart plug on another device is not covered; rename it or keep using exclusions.
- **Calling:** the thermostat is on (not off, unavailable or unknown) and its `hvac_action` is heating, preheating, defrosting or cooling, with the room still below (above) its target when both are known: a thermostat that reports heating because its own switch draws power does not explain a heater stuck on in a room already past its target. A thermostat that reports no `hvac_action` counts when its mode is heat (or cool, heat_cool, auto), the room is at least 0.5° below (above) its target, and, when it lists its modes, it offers heating (cooling): `auto` on a heat-only radiator valve is a schedule, never cooling. Only a room-like target counts, in the home's temperature unit: heating 5 to 30 °C (40 to 86 °F), cooling 10 to 30 °C (50 to 86 °F). So a fridge compartment, a hot-water tank, a sauna or a car cabin exposed as a thermostat never explains anything.
- **Effect:** the finding is otherwise unchanged: same severity, cooldowns and quiet hours, so a unit faulting while it heats still alerts as before. Its alert ends with "Likely from heating, 2 °C outside." instead of asking you to check it (a long device name is cut before the note is), and the full-text record says the same, after the explanation when there is one. With a response language set, the push is the translated explanation, which the explainer is asked to make say the same; no English note is added to it. The explanation is told the draw is likely from heating or cooling but still states the reading and how far above normal it is. LLM triage is told so too (`hvac_explained_by`, the outdoor temperature, and `deviation_pct`, `power_w` (for a deviation, its reading in watts), `duration_min` and `threshold_min`) and asked to weigh the size of the draw: routine heating load can be suppressed, a draw far above normal or running many times the threshold should still be notified. Triage sees no thermostat names.
- **Outdoor temperature:** from the first `weather` entity, or the weather entity or temperature sensor set in **Outdoor temperature entity** (`sentinel_outdoor_temperature_entity`, Advanced setup). Readings in °C, °F or K are used (K is shown in °C); any other unit, a reading outside −90 to 60 °C, or an unavailable entity is left out. A configured entity with no reading gives no temperature rather than another place's. With more than one weather entity, set this option: otherwise the first by entity ID is used, which may be another place. It only adds detail: whether a finding is explained depends on the thermostats alone.

Some rules also check exclusions themselves, in addition to that generic pass. For example, `camera_entry_unsecured` names only the camera in its triggering entities and carries the unsecured lock/door in its evidence, so the generic filter cannot see the entity you excluded. It therefore drops excluded entities before they become evidence, and also refuses to use them as the camera's activity timestamp — otherwise a chatty phantom sensor you silenced would keep the camera looking active and keep firing the alert. `ha_sensitive_entity_exposed_without_pin`, which lists every exposure in one finding, applies exclusions itself too, so excluding one entity removes it from the list instead of dropping the whole finding. Rules that carry other entities only in evidence and do not check exclusions themselves are bugs; if you hit one, open an issue.

Exclusions also suppress **event-driven triggering** when the entity is excluded for its domain-mapped anomaly type or under `"*"` (an exclusion under any other type still filters findings but does not suppress triggers): a state change from a trigger-excluded entity no longer wakes the engine or occupies a slot in the bounded trigger queue. This matters for non-security uses of the `camera` and `person` domains — for example, the `person_location` platform exposes map snapshots as `camera.*` entities whose state flips on every GPS update; without an exclusion these flood the trigger queue with security-critical `camera_entry_unsecured` triggers and crowd out real events. Excluding them with a glob like `{"camera_entry_unsecured": ["camera.map_*"]}` (or under `"*"`) stops both the findings and the trigger noise.

Three things to know before excluding entities:

- **Type keys are exact; only the entries are globs.** `{"camera_entry*": [...]}` matches no anomaly type and is inert (the engine logs a startup warning) — write the full type name, or use the `"*"` key.
- **Every entry must contain a dot, at least one literal character, and be at most 256 characters** (entity IDs are `domain.object`). Match-everything spellings such as `"*"` or `"*.*"` are rejected by the settings form and ignored (with a log warning) if hand-edited into storage — for a security engine, one typo'd pattern must not silently disable all monitoring. To exclude an entity from every rule, use the **Exclude entities from all Sentinel rules** picker (or, for a glob, the `"*"` *type key* in the advanced JSON field).
- **Trigger suppression is entity-level, not per-rule.** A Sentinel wake-up evaluates every rule, so excluding an entity for its domain-mapped type (camera → `camera_entry_unsecured`; person → `open_entry_while_away`; lock → `unlocked_lock_at_night`; alarm_control_panel → `alarm_disarmed_during_external_threat`; this integration's `image.*_last_event` entities → `unknown_person_camera_no_home`; door/window/gate/motion/occupancy binary sensors → their mapped types) stops that entity's state changes from waking Sentinel at all. The image-entity wake-up fires whenever a completed camera analysis publishes (which is when recognition labels can change), so a fresh sighting is evaluated before the 10-minute freshness window expires even on a long polling interval; because those entities carry the source camera, an exclusion against the `camera.*` ID suppresses this trigger too. Findings of *other* anomaly types involving that entity are still produced — but on the polling cadence (`sentinel_interval_seconds`, default 300 s) or when some other entity triggers a wake-up, not instantly from the excluded entity itself. Don't per-type-exclude a real security camera you still want low-latency alerts from; exclusions are for entities that should not drive Sentinel wake-ups at all (map snapshots, template cameras, chatty presence entities). Suppressed triggers are counted in the `triggers_excluded` attribute of the Sentinel health sensor (updated at the end of each run) and logged at debug level.

---

## Notification Behavior

When Sentinel notifications are enabled:

- Mobile push text is compact and plain-language (targeted for small screens).
- Explanation text is normalized before send (markdown/backticks removed, whitespace collapsed).
- `appliance_power_duration`, `plug_on_while_away`, `alarm_disarmed_during_external_threat`, and findings from `baseline_deviation` or `time_of_day_anomaly` rules use deterministic message builders by default (when `sentinel_response_language` is set, the informational types among these defer the mobile body to the translated LLM explanation — see the `sentinel_response_language` row under Options below; security copy stays deterministic in every case). The fixed wording around the figures follows the Home Assistant language (`hass.config.language`; English and Czech today), whether or not `sentinel_response_language` is set; figures, units and entity names are substituted verbatim. The security-devices-unavailable sentence is rebuilt from the figures its rule stores, and the other network and HA-security summaries stay English. Baseline deviation notifications include the measured value in the entity's own unit, the expected value, and percent deviation, with wording matched to the sensor class — power/energy entities get appliance copy (e.g. "Fridge: 4.6W vs usual 85.0W (95% below normal). Check appliance." with subtitle "Fridge: power lower than expected"), while other sensors (humidity, temperature, …) get neutral copy (e.g. "Playroom Attic Humidity: 65.0% vs usual 49.2% (32% above normal). Worth checking." with subtitle "Playroom Attic Humidity: reading higher than expected").
- Open door and window findings (the built-in `open_entry_while_away` rule and approved rules from the open-entry templates, such as `open_entry_at_night_while_away` or `open_any_window_at_night_while_away`) carry a subtitle naming the device, for example "Breakfast Nook Center Right Window open" (Czech: "…: otevřeno"), taken from the entity's friendly name (control and invisible characters removed, capped at 64 characters). It is used only when the entity is a door, window, opening, garage door or cover; an approved rule that picked another device by its name (a lock, a window heater) keeps the rule label rather than calling it "open". The alarm-disarmed subtitle takes the entry's friendly name the same way. Motion findings (approved rules from the motion templates: at night or while the alarm is disarmed, while away, and motion without camera activity) name the sensor in the subtitle the same way, for example "Backyard: motion at night, alarm disarmed": every sensor that is on, two by name and then "+N", so two pushes about two sensors read differently ([#897](https://github.com/goruck/home-generative-agent/issues/897)). The body may be the model's explanation, which can leave the device out, so two pushes about two windows in one room no longer read as one.
- For all other finding types, if explanation text is missing or too long, Sentinel falls back to a deterministic message.
- Fallback urgency wording depends on severity:
  - `high`: *"Urgent: check and secure it now."*
  - `medium`: *"Check soon and secure it if unexpected."*
  - `low`: *"Review when convenient."*
- For `is_sensitive` findings, enrolled person names are replaced with `"a recognised person"` before send. Reserved pipeline labels (`"Unknown Person"`, `"Indeterminate"`) are never redacted — they are not private identities, and rewriting "an unknown person was seen" into "a recognised person was seen" would invert the meaning of a stranger alert.

**Mobile action buttons** (primary action first):

| Button | Behavior |
|---|---|
| `Execute` | Non-sensitive findings with suggested actions. Calls the conversation agent or fires `hga_sentinel_execute_requested`. |
| `Ask Agent` | Sensitive findings with suggested actions. Hands the finding to the agent, which can verify a PIN or alarm code before acting. |
| `False Alarm` | Marks the alert as a false positive (`user_response.false_positive = true` in audit) and lengthens that device's cooldown for the rule. The same alert then stays quiet for the pending-prompt time (`sentinel_pending_prompt_ttl_minutes`, 4 h) counted from the press, so a condition that is still true (a low battery, a door left open) comes back no sooner than if you had not answered ([#1084](https://github.com/goruck/home-generative-agent/issues/1084)). While the hold runs, a grouped push about the same door or window does not name it on its "Also" line. The hold restarts once per push, only while the push's own hold still runs, and only for an alert pushed since Home Assistant last started: a second press, a press after the hold ended, or a press after a restart leaves the hold as it is. The first answer to a push counts: a **False Alarm** on another phone while **Execute** runs does not hold the alert. Its audit reason while held is `pending_prompt`. **Execute**, **Ask Agent** and **Trust device** end the hold instead: if the condition comes back after the action, it alerts once the cooldowns end. |
| `Snooze 24 h` | Suppresses this finding type for 24 hours. |
| `Snooze Always` | Suppresses this finding type permanently. A confirmation notification is sent first; the snooze is written only after the user taps **Confirm**. |

**Grouped findings:** Related findings from one run (same area, a shared device, or a known pairing such as an open door while away and a stranger on camera) are grouped into one push. The push shows the most severe finding that is due, and its last line names the devices of the group's other due findings, most severe first (a stranger on camera is named first, by what was seen, whichever finding leads and when it goes to the same phone: *"Also: Unknown person on Front Camera"*): *"Also: Kitchen Window, Landing Window +2 more"* (Czech: *"Také: …"*). The line is capped at 120 characters, separate from the body, so the body is never cut, and a push carrying it is sent at once rather than held for the burst batch. A finding the line names counts as alerted and waits out the pending-prompt hold (`sentinel_pending_prompt_ttl_minutes`, 4 h) like the shown one. A finding is named only when it is the same type of finding as the shown one (more doors open while nobody is home, say), it has a device of its own and every such device is on the line (a device the shown finding also has, such as the alarm panel behind every alarm-disarmed finding, is left off the line), no other device in the home goes by the same name in any notification (ignoring case; the appliance copy's "Dishwasher" for "Dishwasher Power" counts), it goes to the same notify service as the shown finding (see per-area routing below), and the execution policy would neither act on it automatically nor block it. A finding about the same door or window as the shown one is also folded in, by its condition: *"Also: Garage Window (open while home, alarm disarmed, open too long)"*. This covers the built-in open-entry rule and approved rules from the open-entry, alarm-disarmed-with-open-entry and duration templates, whose condition has a fixed phrase (open while away, open while home, open at night, alarm disarmed, open too long, unlocked too long; Czech too). Each folded finding's own phrase is on the line, an "open" phrase only for a door, window or cover and "unlocked" only for a lock, and "alarm disarmed" only when the panel is the one the push is about or the home has a single alarm panel (`alarm_control_panel`), so it never leaves a panel unidentified. An approved rule from any other template keeps its own push, because its label comes from a name the discovery model wrote, and so does a finding whose phrase is not true of the device (an approved rule that picked a motion sensor by its name). A same-window condition with a fixed phrase is folded in even when it is not due yet, because its pending-prompt hold from an earlier push is still running, and that hold then restarts with this push ([#736](https://github.com/goruck/home-generative-agent/issues/736)). That way one window's rules, which first alerted at different times, come due together and make one reminder, not one push each through the night. It goes in only the room the due findings leave on the line. A condition the user snoozed, one held by presence grace or quiet hours, one whose cooldown a **False Alarm** press lengthened or whose hold a press restarted, and one more severe than the shown finding keep their own push. A condition that first fires after the push still alerts on its own. A device name containing a comma or parentheses is not listed, and a device with its conditions is not named when the text would match another device's name. Any other finding, such as an unlocked lock grouped with an open door, one with no device, or one there was no room for, becomes due again after its cooldown and gets its own push: a device name says what is wrong only when the condition is the one the push describes. Device names are shown without control or invisible characters; a device whose name is blank once those are removed is not named. The buttons act on the shown finding only: **False Alarm** and the snoozes do not touch the named ones. The line comes last, so on most phones it shows when the notification is expanded.

**Full-text record:** A mobile push is cut to 220 characters, and once it scrolls away the rest of the finding is gone. Turn on **Also keep each pushed alert's full text in Home Assistant notifications** (`sentinel_persistent_record`, in Basic and Advanced setup) and every alert sent to a notify service also gets a persistent notification with its full text: the untruncated explanation (with enrolled names removed for sensitive findings), or the fixed copy for security findings. Sensitive camera and person findings do get a record: their fixed copy and "Also:" line can still name a place, a device or a time, which every signed-in user then sees. The record is written before the push, so it is still there when the push fails (a removed or renamed phone, say). Each alert in a burst batch gets its own record next to the batch summary push. An install with no notify service gets one notification per alert as before, and only the summary for a burst batch. A record is kept per anomaly, so the same anomaly alerting again replaces its record instead of adding another; a finding whose details change between runs (a power reading, a running time) counts as a new anomaly and adds a record. Dismiss records in the notification panel as usual. Tapping a push button does not dismiss its record. Home Assistant keeps persistent notifications in memory only, so a restart or update clears every record; the Sentinel audit keeps each finding and its explanation across restarts. Persistent notifications are visible to every signed-in Home Assistant user, including an alert per-area routing sends to one person's phone, so network and Home Assistant security findings (they name devices, tokens and accounts) never get a record: they still reach the phone, and the [security audit](#built-in-static-rules) keeps its details for administrators. No record is written when the notify service is `notify.persistent_notification`, which already posts the alert there. A record is still written when the push fails, and a record that cannot be written never stops the push. Device names and model text in a record are shown as plain text: Markdown links, images and formatting in them are escaped (a bare web address may still show as a link). Off by default, so upgrading does not start filling the notification panel ([#922](https://github.com/goruck/home-generative-agent/issues/922)).

**Per-area routing:** When `sentinel_area_notify_map` maps an area name to a notify service, findings whose triggering entities belong to that area are routed to that service instead of the global `notify_service`.

**Quiet hours:** Configure in the Sentinel subentry (Advanced setup) to suppress notifications for selected severities during a nightly window:

| Option | Description |
|---|---|
| `sentinel_quiet_hours_start` | Local hour (0–23) the window opens; `Disabled` turns quiet hours off |
| `sentinel_quiet_hours_end` | Local hour (0–23) the window closes; windows may wrap midnight (e.g. 22:00–07:00), and start = end means all day |
| `sentinel_quiet_hours_severities` | Severities suppressed during the window (default: `low` only) |

Both start and end must be set for quiet hours to take effect. Findings with severities outside the list are still delivered, and suppressed findings remain in the audit trail (individual findings carry the reason code `quiet_hours`).

---

## LLM Triage (Optional)

When `sentinel_triage_enabled` is `true`, each finding passes through an LLM triage step before notification delivery (requires autonomy level ≥ 1). The one exception is reserved for automatic actions: a finding whose action Sentinel itself runs, or would have run in a [dry run](#dry-run-of-automatic-actions), is never sent to triage, so a model cannot cancel it. Triage can only suppress notification delivery — it cannot alter any finding field, and on timeout or error the decision is always `notify`.

- The triage prompt uses a restricted input allowlist — only sanitized fields are sent: `type`, `severity`, `confidence`, `is_sensitive`, `entity_count`, `suggested_actions_count`, and a small set of optional derived evidence (`is_night`, `anyone_home`, `recognized_people_count`, `unknown_person_present`, `last_changed_age_seconds`), plus, for a finding of an approved low-battery rule only, `battery_level_pct` (the lowest low reading, rounded down to a step of 5, so a 1% drop does not ask triage again but a much lower one does) and `battery_threshold_pct`, and, for a `plug_on_while_away` finding only, `threshold_min` (the wait you set) and `away_min` (how long everyone has been away, rounded down to that wait times a power of two — 10, 20, 40 … for a 10-minute wait — so triage is asked again only as the time away doubles, never shown below the wait). `recognized_people_count` counts enrolled identities only — reserved labels like "Unknown Person" are surfaced via the separate `unknown_person_present` flag so triage cannot mistake a stranger for a recognized resident. Raw entity state values, attribute strings, area names, and free-form evidence text are never included.
- Triage returns a `decision` (`notify` or `suppress`) and a `reason_code` for audit.
- A finding of an approved low-battery rule whose lowest low reading is at or below 10% (`SENTINEL_TRIAGE_BATTERY_FLOOR_PCT`) is not sent to the model: it passes triage with `reason_code: triage_battery_floor`, so the model can never suppress a nearly empty battery, and an earlier suppression of the same battery just above 10% does not hold it either. Quiet hours, snooze and cooldowns still apply as to any alert. It uses no slot of the run's triage limit, gets its explanation, and is left out of `triage_suppress_rate`; once chat has taken the model in a run it passes through as `triage_deferred` instead (still notified, no explanation call). The built-in `phone_battery_low_at_night` rule is not covered.
- `triage_confidence` is recorded in the audit log but does not gate execution.
- Triage cannot alter any finding field — it can only gate the notification.
- A low or medium finding triage suppressed is not sent to the model again until its cooldown would have let it through, so a standing finding whose details stay the same costs one call per cooldown, not one per run. A finding whose reading moves (a baseline deviation, a sensor threshold) counts as a new finding each time it moves, and is asked again. Only that exact finding is held: if anything the model is shown changes (the finding's details, its severity, night or day, whether anyone is home, the size of a power draw heating or cooling explains, a person's label), it is asked again at once, and other devices of the same type are unaffected. So a power draw heating or cooling explains, whose figures move, is still asked every run. Only the first answer is audited. High severity findings are asked every time, so one wrong answer on a serious alert is corrected by the next run, and so are change alerts (a new device, a new UPnP mapping, a public IP change), since a new change can look just like an old one. The answer is kept in memory, so a restart asks again.
- Fails open: on timeout or error the decision becomes `notify` with `reason_code: triage_error`.
- Bounded per run on a shared local model ([#866](https://github.com/goruck/home-generative-agent/issues/866); a cloud provider, a local server marked `model_provider_uncontended`, or a Sentinel Model on servers no Conversation, camera, summarization or embedding model can reach, [#877](https://github.com/goruck/home-generative-agent/issues/877), is never limited): a run sends at most `sentinel_triage_max_per_run` findings to the model (default 5) and the rest of that run's findings pass through with `reason_code: triage_cap`; consecutive calls are one second apart, across runs too; and once a call in a run is deferred or cancelled by chat, the run's remaining findings pass through with `reason_code: triage_deferred`. A finding that passes through is notified as if triage were off, and gets no explanation call either. Explanation calls are capped per run at the same limit and spaced by the same gap, triage on or off, and once an explanation call is deferred to chat the run's remaining explanations are skipped, so a run makes at most the limit in triage calls plus the limit in explanation calls. Slots go in dispatch order: the built-in rules first, then the dynamic and baseline rules, so with more findings than the limit it is the dynamic and baseline findings that pass through; raise the limit if those are the ones you rely on triage to filter. The `sentinel_health` sensor's `triage_calls_last_run` and `triage_passed_through_last_run` show the last run's counts, and `triage_suppress_rate` counts only the findings the model decided on (a call that timed out or failed does not count).

**Configuration** (in the Sentinel subentry, Advanced setup — reconfiguring an existing Sentinel opens the full settings form directly):

| Option | UI label | Default | Description |
|---|---|---|---|
| `sentinel_triage_enabled` | Enable LLM triage of findings | `false` | Enable LLM triage |
| `sentinel_triage_timeout_seconds` | Triage timeout (seconds) | `10` | Max time to wait for triage LLM response |
| `sentinel_triage_max_per_run` | Triage calls per run (most) | `5` | Most findings one run sends to the triage model; the rest pass through untriaged. The same limit caps a run's explanation calls. Local shared models only: a cloud or uncontended model is never limited |

Triage is off by default and costs one extra LLM call per finding. It requires a
configured chat model and autonomy level ≥ 1 — at level 0, or while suppression
state is read-only, the switch has no effect. Basic setup does not expose it.

---

## Baseline Collection (Optional)

When `sentinel_baseline_enabled` is `true` and `sentinel_enabled` is `true`, a background `SentinelBaselineUpdater` task writes rolling statistical summaries (per entity, per metric) to a `sentinel_baselines` PostgreSQL table on a configurable cadence.

On each detection cycle the engine reads current baseline values and passes them to dynamic-rule evaluators. Two temporal templates are always registered:

- **`baseline_deviation`** — fires when a numeric entity state deviates from its rolling average by at least `threshold_pct` percent (default `50.0`). A temperature or an air pressure is judged by distance instead ([#959](https://github.com/goruck/home-generative-agent/issues/959)): 10 °C (18 °F) or 15 hPa from the average, converted to the sensor's unit. A percentage misfires on a temperature near zero and can never be reached by air pressure. A temperature is a sensor in °C or °F with the `temperature` device class or none (in K only with the class). Air pressure is a sensor with the `atmospheric_pressure` device class, or one with `pressure` or no class that reports in hPa, mbar, inHg or mmHg and averages between 800 and 1100 hPa; a boiler, pool or tyre pressure sensor keeps the percentage. A rule's `threshold_abs` param, in the sensor's unit, sets the distance for any sensor, and a rule that carries its own `threshold_pct` keeps the percentage (`patch_dynamic_rule` sets either). For these sensors the same distance replaces the percent floor of `time_of_day_anomaly`, `sentinel_baseline_drift_threshold_pct` included.
- **`time_of_day_anomaly`** — fires when a numeric entity state differs from the expected hour-of-day rolling average by more than `threshold_pct` percent (default `50.0`). When day-of-week baselines are enabled, this template uses a weighted blend of the DOW-hour mean and the global hourly mean, transitioning smoothly from global to DOW baselines as data accumulates.

Both templates produce no findings while the table is empty — baselines accumulate over time.

When an entity's baseline is established (it reaches `sentinel_baseline_min_samples` samples), Sentinel posts a persistent notification. It posts one notice, not one per entity: entities that start sampling together are established together ([#791](https://github.com/goruck/home-generative-agent/issues/791)). Until you dismiss it, each later cycle adds its entities to the notice rather than replacing it, so nothing is lost while it waits unread. It names up to 10 entities, the newest first, and counts the rest ("…and 226 more"). Dismissing it starts the next one afresh. Reloading the integration keeps the notice and what it lists; a Home Assistant restart clears both. `sentinel_reset_baseline` takes a reset entity off the notice (posting it again without that entity) and dismisses a notice it leaves empty. These notices appear at every autonomy level, including 0. There is no "baseline drift" notice: an earlier one never fired and was removed, because a percent change in a slow rolling average tells one change many times over ([#807](https://github.com/goruck/home-generative-agent/issues/807)). A reading far from its baseline is reported by the `baseline_deviation` and `time_of_day_anomaly` findings.

**Network counters.** When the security audit is on, the network section's counters (`network.client_count`, `network.threats_day`, and, with eero's Activity option for clients, each connected device's `network.client.<key>.data_up_day_bytes` and `data_down_day_bytes`; the rates, signal, and blocked count stay on the client for display) are stored as baselines too, alongside the entities: the engine offers them every detection cycle and the updater writes them in its own loop at its own interval, so the detection cycle never waits on the database for them. They raise no establishment notice (they are not entities, and dozens of clients would crowd out the entities the notice names), they get no day-of-week rows (the usage rule reads the hourly profile), they are left out of the discovery prompt's baseline-ready list and the health sensor's baseline counts (they are not entities), and rows not refreshed for 30 days (a visitor, a rotated address) are deleted. Their statistics come back into the snapshot as `network.counter_baselines` for `network_client_usage_anomaly`: only the two hour buckets that rule reads, and only once at least one device reporting traffic is covered (the audit notes how many are not). The counter ids carry the pseudonymized client key, never an address; `sentinel_reset_baseline` accepts them, so one device's history can be reset. The sensors a router integration creates (eero makes a rate, signal, and, with the Activity option, a traffic sensor for every client it tracks) are not baselined as entities: dozens of them would crowd the establishment notice and drift on every poll, and their ids can carry a MAC; rows written for them before this rule are deleted once.

**Baseline freshness states:**

| State | Meaning |
|---|---|
| `fresh` | Baseline updated within the freshness threshold |
| `stale` | Baseline exists but is older than the freshness threshold |
| `unavailable` | No baseline record exists for this entity/metric |

**Configuration** (in the Sentinel subentry):

| Option | Default | Description |
|---|---|---|
| `sentinel_baseline_enabled` | `false` | Enable baseline collection |
| `sentinel_baseline_update_interval_minutes` | `15` | How often baselines are recalculated |
| `sentinel_baseline_freshness_threshold_seconds` | `3600` | Age after which a baseline is considered stale |
| `sentinel_baseline_min_samples` | `20` | Minimum samples before a global baseline is usable |
| `sentinel_baseline_max_samples` | `500` | Rolling window size; older samples discarded when reached |
| `sentinel_baseline_drift_threshold_pct` | `30.0` | With weekly patterns on, the minimum percent deviation `time_of_day_anomaly` uses in a day-of-week slot that has data, measured from that slot's expected value (blended with the hourly average until the slot has `sentinel_baseline_dow_min_samples` samples); once the slot has a spread, the threshold is the larger of this and twice its standard deviation. `baseline_deviation`, and `time_of_day_anomaly` without weekly patterns or in a slot with no data yet, use the rule's own `threshold_pct` (default `50.0`). Not shown in the Sentinel setup form, so it is always `30.0`. |
| `sentinel_baseline_weekly_patterns` | `false` | Enable per-(day-of-week, hour) baselines for `time_of_day_anomaly` |
| `sentinel_baseline_dow_min_samples` | `4` | Observations per DOW-hour slot before blend weight reaches 1.0 |
| `sentinel_baseline_sustained_minutes` | `45` | Minutes a cyclical-load entity (fridge, freezer, compressor) must remain anomalous before a notification fires. Set to `0` to disable the gate. |

> **Tuning `sentinel_baseline_sustained_minutes` for cyclical loads**
>
> Appliances with a natural on/off duty cycle — refrigerators, freezers, and anything with a compressor — will always read far below their time-averaged baseline while the compressor is idle. Sentinel suppresses these transient deviations until they have persisted for `sentinel_baseline_sustained_minutes` across consecutive detection cycles. The default of 45 minutes is chosen because normal compressor off-cycles typically last 20–40 minutes, while genuine malfunctions (door left open, failed compressor) sustain for hours. If your fridge has unusually long idle cycles you may need to raise this value; if you want faster alerting for high-value appliances you can lower it or set it to `0` to fire immediately.

---

## Action Flows

When a user taps an action button, Sentinel uses a two-tier dispatch strategy: it first attempts to call the HGA conversation agent directly via `conversation.process`; if no conversation entity is available it falls back to firing a Home Assistant event.

### Execute (non-sensitive findings)

1. **Agent available** — calls the conversation agent with a prompt that includes the detection timestamp, alert-time evidence snapshot, and suggested actions. The agent calls `GetLiveContext` to check whether the alert condition is still active (state may have changed since detection). If still active it executes the suggested action; if the condition has since resolved it explicitly acknowledges the original alert and confirms resolution. Its reply is pushed back as a mobile notification (when `notify_service` is configured).
2. **Agent unavailable** — fires `hga_sentinel_execute_requested` so a blueprint or automation can handle it.
3. **Sensitive finding** — blocked with status `blocked`.

### Ask Agent / Handoff (sensitive findings)

1. **Agent available** — calls the conversation agent with a security-focused prompt that includes the detection timestamp and alert-time evidence. The agent calls `GetLiveContext` to check whether the condition is still active before acting. It can verify a PIN or alarm code before executing. Its reply is pushed back as a mobile notification.
2. **Agent unavailable** — fires `hga_sentinel_ask_requested` (includes a `suggested_prompt` field) so a blueprint can route it to the agent.

### Event payloads

Both `hga_sentinel_execute_requested` and `hga_sentinel_ask_requested` include:

- `requested_at`, `anomaly_id`, `type`, `severity`, `confidence`
- `triggering_entities`, `suggested_actions`, `is_sensitive`, `evidence`
- `detected_at` — UTC ISO 8601 timestamp when the finding was first detected
- `mobile_action_payload`

`hga_sentinel_ask_requested` additionally includes `suggested_prompt` — a ready-to-use natural-language prompt for the conversation agent.

---

## Blueprints

Three draft blueprints are in the `blueprints/` folder:

| Blueprint | What it does |
|---|---|
| `hga_sentinel_execute_router.yaml` | Routes `hga_sentinel_execute_requested` by `suggested_actions` to scripts (`arm_alarm`, `check_appliance`, `check_camera`, `check_sensor`, `close_entry`, `lock_entity`) with default fallback support |
| `hga_sentinel_execute_escalate_high.yaml` | Handles only `severity: high` execute events; can send persistent notifications, mobile push, and optional TTS |
| `hga_sentinel_ask_router.yaml` | Routes `hga_sentinel_ask_requested` events to the HGA conversation agent; the agent receives `suggested_prompt`, can verify a PIN, and sends its response back as a notification |

**Recommended order:**
1. Start with `hga_sentinel_execute_escalate_high.yaml` for immediate high-priority visibility.
2. Add `hga_sentinel_execute_router.yaml` when you have scripts ready for action-specific handling.
3. Add `hga_sentinel_ask_router.yaml` as a fallback for sensitive findings.

**Importing blueprints:**
1. Open **Settings → Automations & Scenes → Blueprints**.
2. Import each YAML from the `blueprints/` directory.
3. Create automations from the imported blueprints and configure inputs.

**Script contract for router targets:**

Router script calls pass one object in `data.sentinel_event`. The object matches the execute event payload and includes `requested_at`, `anomaly_id`, `type`, `severity`, `confidence`, `triggering_entities`, `suggested_actions`, `is_sensitive`, `evidence`, and `mobile_action_payload`.

Store scripts in **Settings → Automations & Scenes → Scripts** (or `scripts.yaml`). Assign stable script entity IDs (e.g. `script.hga_check_camera_flow`) so they can be selected in the router blueprint.

<details>
<summary>Example script targets</summary>

**check_appliance:**
```yaml
alias: HGA Check Appliance Flow
mode: queued
fields:
  sentinel_event:
    description: Sentinel execute event payload
sequence:
  - action: persistent_notification.create
    data:
      title: "HGA Appliance Follow-up"
      message: >
        Type={{ sentinel_event.type }},
        severity={{ sentinel_event.severity }},
        entities={{ sentinel_event.triggering_entities | join(', ') }}.
  - action: notify.mobile_app_phone
    data:
      title: "HGA Appliance Follow-up"
      message: >
        Suggested actions:
        {{ sentinel_event.suggested_actions | join(', ') if sentinel_event.suggested_actions else 'none' }}
```

**check_camera:**
```yaml
alias: HGA Check Camera Flow
mode: queued
fields:
  sentinel_event:
    description: Sentinel execute event payload
sequence:
  - action: notify.mobile_app_phone
    data:
      title: "HGA Camera Follow-up"
      message: >
        Camera-related event {{ sentinel_event.type }}.
        Entities={{ sentinel_event.triggering_entities | join(', ') if sentinel_event.triggering_entities else 'none' }}.
  - action: persistent_notification.create
    data:
      title: "HGA Camera Follow-up"
      message: >
        Evidence: {{ sentinel_event.evidence }}
```

**lock_entity:**
```yaml
alias: HGA Lock Entity Follow-up
mode: queued
fields:
  sentinel_event:
    description: Sentinel execute event payload
sequence:
  - variables:
      lock_id: >
        {% set ids = sentinel_event.triggering_entities | default([], true) %}
        {{ ids[0] if ids else '' }}
  - choose:
      - conditions:
          - condition: template
            value_template: "{{ lock_id.startswith('lock.') }}"
        sequence:
          - action: lock.lock
            target:
              entity_id: "{{ lock_id }}"
    default:
      - action: persistent_notification.create
        data:
          title: "HGA Lock Entity Follow-up"
          message: >
            Could not resolve lock entity from event:
            {{ sentinel_event.triggering_entities | default([], true) }}
```

Tip: if your script needs the raw mobile action callback details, read `sentinel_event.mobile_action_payload`.
</details>

---

## Supported Generated Rule Templates

Rules generated by Discovery and activated via `approve_rule_proposal` must map to one of these templates.

The lock and entry templates (`unlocked_lock_*`, `alarm_disarmed_open_entry`, `open_entry_*`, `open_any_window_at_night_while_away`, `multiple_entries_open_count`, and `entity_state_duration` on a lock or a door, window or lid sensor, as in "lock unlocked too long") skip a car's lock, door, window or lid while its GPS tracker places the car away from home, the same way `unlocked_lock_at_night` does, even when the rule was approved for that one entity. They alert on it again once the car is parked at home. Each skip is logged at debug level. In `camera_entry_unsecured`, such a car's sensors also no longer count as activity at a camera that reports none of its own.

**Security / presence**

| Template | Description |
|---|---|
| `unlocked_lock_when_home` | Lock unlocked while someone is home |
| `unlocked_lock_while_away` | Lock unlocked while no one is home |
| `alarm_disarmed_open_entry` | Alarm disarmed with an entry sensor open |
| `alarm_state_mismatch` | Alarm in a state that contradicts current or expected occupancy. `armed_home` and `armed_night` with `expected_presence=home` are never treated as a mismatch |
| `open_entry_when_home` | Entry open while someone is home |
| `open_entry_while_away` | Entry open while away |
| `open_entry_at_night_when_home` | Entry open at night while home |
| `open_entry_at_night_while_away` | Entry open at night while away |
| `open_entry_at_night` | Entry open at night regardless of occupancy |
| `open_any_window_at_night_while_away` | Any window open at night while away |
| `multiple_entries_open_count` | N or more entries open simultaneously |
| `unknown_person_camera_no_home` | Face recognition reports an "Unknown Person" on camera while away (fresh sighting only; suppressed when an enrolled person accompanies the stranger) |
| `unknown_person_camera_when_home` | Face recognition reports an "Unknown Person" on camera while home (same freshness and accompanied-guest suppression) |
| `motion_detected_at_night_while_alarm_disarmed` | Motion at night with alarm disarmed |
| `motion_detected_at_night_while_away` | Motion at night while nobody is home. PIR sensors tripped by pets and outdoor camera VMD entities can make this rule noisy — scope it to interior sensors that pets cannot reach, or snooze per rule |
| `motion_detected_while_away` | Motion while nobody is home, any hour. Same pet/VMD noise caveat as the night variant, and daytime adds benign visitors (cleaners, deliveries) — defaults to low severity for that reason. At night the finding escalates to medium (the night template's judgment) so the default quiet-hours config (`low` suppressed overnight) cannot mute a 2am intrusion signal. Approving this template for sensors an existing rule of the SAME template already covers reports `covered_by_existing_rule`; a `motion_detected_at_night_while_away` rule on the same sensors is a different template and both will alert on night motion — replace the night rule (or snooze it) when adopting the day-agnostic sibling |
| `motion_without_camera_activity` | Motion sensor active without corresponding camera activity |
| `motion_while_alarm_disarmed_and_home_present` | Motion with alarm disarmed and person home |

**Duration / staleness**

| Template | Description |
|---|---|
| `entity_state_duration` | Lock or entry held in a state (e.g. unlocked, open) beyond a time threshold |
| `entity_staleness` | Person or sensor entity not updated within an expected window |

**Sensors / appliances**

| Template | Description |
|---|---|
| `sensor_threshold_condition` | Numeric sensor exceeds a threshold, or falls below one, with optional night/away/home condition. A threshold written with a power unit ("above 1.5 kW") is stored with it as `threshold_unit` and compared in watts, whatever power unit the sensor reports in; without one, or on a sensor with no power unit, the comparison is number against number |
| `low_battery_sensors` | Battery sensor at or below a threshold |
| `unavailable_sensors` | All listed sensors (`sensor.*` or `binary_sensor.*`, e.g. occupancy/presence) simultaneously in `unavailable` state — stays quiet while any of them is still reporting. If one of the listed entities no longer has a state in Home Assistant (renamed, re-paired under a new ID, disabled or removed), neither this rule nor `unavailable_sensors_while_home` can fire; Sentinel logs a warning naming the rule and the missing entities |
| `unavailable_sensors_while_home` | Any listed sensor (`sensor.*` or `binary_sensor.*`) in `unavailable` state while someone is home — one finding per unavailable sensor |

**Baseline / temporal**

| Template | Description |
|---|---|
| `baseline_deviation` | Numeric entity deviates from its rolling average |
| `time_of_day_anomaly` | Numeric entity differs from expected hour-of-day rolling average |

**Network** (need a router integration; see *Setting up eero*)

| Template | Description |
|---|---|
| `network_client_present_when` | A router client is connected under a condition it should not be: while nobody is home, while someone is home, at night, or any combination the candidate cites. The client is addressed by its pseudonymized key (`network.clients[key=<key>].connected` in the evidence paths), so the rule survives a rename and stores no address. Medium |
| `network_client_absent_when` | A router client the router lists as not connected, under the cited condition: a camera that should always be on the network, a device that should be there at night. A client the run does not list at all is unknown rather than absent, so a failed poll never reads as a device that left. Low |
| `network_posture_equals` | A router setting is at the value the rule watches for (`network.posture.<setting>`): UPnP, guest Wi-Fi, IPv6, or dynamic DNS turned on, WPA3, threat blocking, or ad blocking turned off. When the candidate's wording does not name a value, the value that opens the network is watched. A setting-and-value pair a built-in rule already reports (UPnP on, dynamic DNS on, WPA3 off, threat blocking off) is refused as covered by that rule, so it never double-alerts. Medium |

Network findings use the same deterministic copy as the built-in network rules (the summary names the device as the other client alerts do and is never paraphrased by the explainer), and the discovery model sees only the reduced network section: each client's pseudonymized key, the name Home Assistant shows, whether it is connected, the guest flag, and the boolean router settings. No address, hostname, or entity id of the router integration reaches it, and a device whose only name carries an address (a router naming an unresolved client by its MAC) is shown by manufacturer and key. A candidate is refused, with the reason on the card, when it cites both an entity and the network (the entity condition would silently vanish from the approved rule), when it cites a device or setting the model was not shown, or when its wording argues both ways (a device connected while another is offline; a setting both on and off).

---

## Discovery, Deduplication, and Proposals

### How discovery works

Discovery uses an LLM to suggest new rule candidates based on the current home snapshot. Candidates are:

1. Deduplicated against active static and dynamic rules, existing proposal drafts (including rejected), and recent discovery records.
2. Stored as proposal drafts with status `draft`.
3. Reviewed by the user (promote → approve or reject).
4. When approved and successfully mapped to a supported template, the dynamic rule is registered and an immediate evaluation cycle runs.

When the security audit is on and a router integration is set up, the snapshot the model sees also carries a `network` section (see the *Network* group under *Supported Generated Rule Templates*), and the prompt describes the three network patterns and the paths to cite. Clients are cut first when the snapshot exceeds its character budget.

### Novelty checks

Candidates with a resolvable subject and predicate are matched by a deterministic semantic key (`v1|subject=...|predicate=...|...`). Candidates without a resolvable subject/predicate fall back to a title+summary hash (`ident|sha256=...`).

**Battery evidence backfill:** the discovery prompt requires a candidate that names an entity to cite it in `evidence_paths`, and the model does not always comply — a low-battery candidate routinely writes the device address into its `candidate_id` and prose ("`low_battery_sensor_0xffffaa67127301f8`") while citing nothing at all. Such a candidate cannot key semantically, so it can never dedup against a properly-evidenced proposal about the very same sensor, and both cards sit on the approval queue as separate ideas; it also normalizes to no template, so approving it could only ever mark it unsupported. The engine therefore resolves the address deterministically instead of trusting the instruction: if exactly one battery-level sensor in the snapshot carries that address as a whole token in its entity ID, the matching `entities[entity_id=…].state` path is added and the candidate is marked `evidence_backfilled`. Zero matches or two or more resolve nothing and the candidate keeps its identity-hash behavior — attaching the wrong sensor would let a genuine low-battery card be dropped as a duplicate of an unrelated one, which is worse than a repeat. Only the `0x`-prefixed hardware-address form is recognized as a device identity (a room name and a device address are syntactically indistinguishable), and only candidates that key nothing are eligible. The address is located by shape: the slug must contain exactly one device-shaped token and every other token is ignored, so a slug written in the home's language (`nizka_baterie_senzoru_0x…`) or decorated by the model (`…_again`) resolves the same address — the earlier rule stripped a list of English topic words and required a sole leftover, which excluded both. The low-battery signal that gates the whole path is still read from an English surface (slug, `pattern`, or `suggested_type`), shared deliberately with the keying leg. Backfilled candidates dedup by semantic key from then on, in both arrival orders, and can be approved into a real `low_battery_sensors` rule ([#571](https://github.com/goruck/home-generative-agent/issues/571)).

**Hint keys vs. filter keys:** The engine maintains two distinct key sets each cycle:

- **`hint_keys`** — sent to the LLM as "already covered" topics so it avoids proposing duplicates. Contains active rule keys and keys from `pending` or `rejected` proposals only. Approved proposals are intentionally excluded: their coverage is tracked by the live rule via `rule_semantic_key`. If the user later disables the rule, the topic becomes re-proposable.
- **`filter_keys`** — used for post-hoc deduplication of LLM output. Superset of `hint_keys`, plus keys from historical discovery records.

**Baseline coverage check:** When computing which baseline-ready entities lack monitoring (the "monitoring gap" surfaced to the LLM), only keys with a `|template=baseline_deviation|` or `|template=time_of_day_anomaly|` marker are counted as coverage. These markers are emitted exclusively by `rule_semantic_key()` for live statistical monitoring rules. Candidate keys (from pending, rejected, or historical proposals) never contain `|template=…|`, so rejected bundle proposals listing many entities cannot accidentally suppress individual per-entity proposals.

**Cumulative energy sensor filtering:** Entities whose ID ends in `_energy` (cumulative kWh totals) are excluded from the monitoring gap list before it is injected into the discovery prompt. A monotonically increasing counter cannot produce a meaningful rolling-average baseline, so any candidate the LLM proposed for such an entity would be rejected by normalization anyway. The LLM is additionally instructed to use `_power` (instantaneous Watts) sensors in `evidence_paths` when proposing baseline or time-of-day anomaly candidates.

**Battery-level sensor filtering:** Battery-level sensors (the charge percentage of a device or phone) are likewise excluded from the monitoring gap list. A battery percentage declines monotonically, so a rolling-average baseline on it is only a laggy low-battery detector — threshold rules are the right tool, and gap-hinting these sensors made the LLM propose occupancy- and night-conditioned battery candidates that the low-battery threshold template never evaluates. Classification is metadata-first: a live `device_class: battery` marks a charge level whatever the entity ID says, and any other declared device class or a non-`%` unit marks a telemetry stream; otherwise (no metadata, or a bare `%` unit) the entity-ID heuristic decides — a measurement token after the battery token (`sensor.battery_power` on a home battery) is real telemetry that stays baseline-eligible and gap-hinted (though normalization cannot yet register a baseline rule for a battery-named measurement stream — tracked in TODOS.md), while device-named battery levels (`sensor.front_door_battery`, `sensor.garage_temperature_sensor_battery`) are excluded. The discovery prompt additionally instructs the model never to condition a battery-level candidate on occupancy or time of day (a notable battery level should surface as a plain low-battery threshold idea), and a battery candidate whose subject evidence is only battery sensors shares one context-free dedup key that matches the `low_battery_sensors` rule a promotion registers — so occupancy/night variants of the same battery idea no longer pile up as distinct novel candidates, and an activated rule suppresses re-proposals of it. Mixed candidates — a motion or camera proposal that merely cites a battery sensor — keep their original keying (known residual mismatch shapes are tracked in TODOS.md).

**Which sensors discovery sees:** The snapshot sent to the discovery LLM is a reduced view of the home. For the `sensor` domain it admits only these device classes: `power`, `energy`, `battery`, plus the environmental classes `temperature`, `humidity`, `pressure`, `atmospheric_pressure`, `carbon_dioxide`, `carbon_monoxide`, `pm25`, `pm10`, `aqi`, `moisture`, and `illuminance` ([#541](https://github.com/goruck/home-generative-agent/issues/541) — previously environmental readings were invisible, so the LLM could only reach an attic temperature sensor through its battery entity and proposed physically-wrong "power anomaly" cards for it). Environmental states are integer-rounded in the reduced snapshot only (`83.66` → `84`) to control token cost and let same-area sensors group; rules always evaluate the full-precision state from the full snapshot. The reduced view is capped at 100 entities, and environmental sensors earn no recency bonus in the ranking that decides who makes the cut — they re-report continuously, so recency carries no anomaly signal for them — which keeps a chatty temperature fleet from systematically crowding idle door contacts and locks out of the snapshot (score ties still break alphabetically; a per-class budget is tracked in TODOS.md).

**Environmental sensor discovery:** Environmental candidates route through the same statistical branch as power sensors: prose with an explicit numeric threshold ("above 95" — comma-grouped thousands like "exceeds 1,000 ppm" and locale comma decimals like "above 20,5" both parse, while durations such as "over 2 hours" never read as thresholds; a number followed by a duration, a multiple or a statistic, such as "under 30 seconds", "2 standard deviations" or "150% of normal", is not a reading either ("80% of the time" is); on environmental sensors, low-side wording like "drops below 3", "under 30%" or "below -18" makes a rule that fires strictly under the threshold, for a freeze or dry-air warning, unless the wording describes the normal range ("normally stays below 60%"); power and energy candidates get no low-side rule, since "power below 5 W" is an idle appliance; and when the text names both sides the rule watches the high side) registers `sensor_threshold_condition` (which keeps any night/occupancy conditions), anything statistical registers `baseline_deviation` — or `time_of_day_anomaly` for cyclical loads like `sensor.fridge_temperature`, for illuminance (which swings between 0 and tens of thousands of lux at every dawn and dusk, so a rolling-average baseline would false-fire twice daily; the per-hour template models the cycle), and for any candidate whose prose explicitly asks for a time-of-day pattern — a requested per-hour comparison is never silently downgraded to a rolling baseline. Staleness-worded candidates ("has not updated in 12 hours") bypass the statistical branch entirely and keep registering the dead-sensor `entity_staleness` rule, so stale-sensor detection is never misread as a value threshold. Because environmental readings follow weather and HVAC cycles rather than occupancy, the discovery prompt bans conditioning them on `derived.anyone_home` / `not derived.anyone_home`, and statistical environmental candidates share one context-free dedup key that matches the rule a promotion registers — the same anti-pile-up discipline applied to battery candidates above. The prompt ban is also enforced deterministically: field data showed the discovery LLM decorating environmental statistical candidates with occupancy/daytime context anyway ("Garage Temperature Statistical Deviation While Away During Day"), promising conditioning the activated context-free rule never has — so before such a candidate is keyed and stored (and again at the promote, approve, and preview boundaries, covering candidates stored before this enforcement existed), the engine strips the occupancy/night `derived.*` evidence paths (every spelling the canonical evidence-path parser recognizes, including quoted, `!`-negated, and `is false` forms), pure-decoration clauses and parentheticals from its title, summary, and pattern (a clause is removed only when its content is entirely occupancy/time vocabulary — "while nobody is home" comes off, while "when the home temperature deviates", "Home Assistant", and "the 7-day average" always survive), and trailing context tokens from its `candidate_id` (which seeds the rule ID), then marks it `environmental_context_stripped`. Candidates with numeric-threshold prose, availability candidates, and every non-environmental leg pass through untouched, and a sanitized candidate must derive the exact same dedup key as the original — any drift reverts the sanitize wholesale. Prose stripping is best-effort (a leading "Nighttime" adjective can survive); the structural strips and the context-free key are the guarantees. The two guards that judge LLM honesty (concrete-evidence and entity-text-mismatch) run before sanitization, on the model's actual output. Threshold candidates keep their context in both params and key, since a night-gated overheat rule genuinely differs from an all-hours one — note that an approved high-side `sensor_threshold_condition` rule's semantic key does not yet cover re-proposals of the same idea, while a low-side rule's does (a pre-existing residual shared with power thresholds, backstopped by the discovery-history dedup filter and tracked in TODOS.md). The environmental signal is matched on whole tokens from prose or evidence entity IDs (`temp` fires on `sensor.attic_temp`, never on "attempt"), and the `candidate_id` slug alone never routes a candidate ([#522](https://github.com/goruck/home-generative-agent/issues/522) posture). Battery-named telemetry such as `sensor.battery_temperature` keeps its pre-existing treatment.

Discovery records include:
- `semantic_key` — canonical normalized key
- `dedupe_reason` — `novel`, `existing_semantic_key`, `existing_identity_hash`, or `batch_duplicate`
- `filtered_candidates` — candidates removed before or during dedupe with their reason, including `derived_only_paths` (every evidence path is `derived.*` context with no concrete entity, so the candidate can never be promoted) and `entity_text_mismatch` (candidate prose names known entities that its evidence paths do not cite)
- `environmental_context_stripped` — `true` on an environmental statistical candidate whose occupancy/night decoration was removed by the deterministic sanitizer described above; absent otherwise
- `evidence_backfilled` — `true` on a low-battery candidate whose battery sensor the engine resolved from the device address it named (see **Battery evidence backfill** above); absent otherwise

### Structured occupancy and night context

Away/home/night context for a candidate resolves primarily from the structured `derived.*` evidence paths the model cites — `derived.anyone_home`, the exact string `not derived.anyone_home`, and `derived.is_night` — through a single shared resolver ([`sentinel/evidence_paths.py`](../custom_components/home_generative_agent/sentinel/evidence_paths.py)) used identically by template normalization, semantic dedup keys, and the proposals card (which mirrors the resolver in JS; canonicalization test vectors pin the server resolver's behavior the JS mirror is written against). English keyword matching remains only as a legacy fallback for candidates generated before the prompt required structured context. Spelling variants canonicalize to the same signal: `NOT`/`!` prefixes, `== false` / `off` / `no` comparisons (including the `is` idiom), quote-wrapped paths, stacked negations, and bare `anyone_home` / `is_night` without the `derived.` prefix. An explicit `derived.is_night == false` blocks the night fallback instead of triggering it.

The discovery prompt's CONTEXT REQUIREMENT clause instructs the model to cite these paths whenever a candidate depends on occupancy or nighttime context — and to omit the occupancy paths when it doesn't, so an over-cited path cannot silently narrow an occupancy-agnostic rule.

**Superset coverage in dedup:** an always-on unavailable-sensors rule (`night=any|home=any`) also covers its night/occupancy-scoped variants, so the occupancy-scoped version of a rule you already approved is not re-proposed (approving that duplicate would double-alert on every occupied-hours outage). Coverage is deliberately limited to the unavailable-sensors family — templates whose firing condition lives outside the dedup key (motion-without-camera, alarm-disarmed entry) are never treated as supersets, so genuinely distinct night/away ideas still surface. After upgrading, some previously seen candidates may be re-proposed once while their stored dedup keys migrate to the structured form; they dedup normally afterwards.

### Proposal lifecycle

| Status | Meaning |
|---|---|
| `draft` | Candidate stored, awaiting review |
| `approved` | Mapped to a template and registered as a dynamic rule |
| `rejected` | Excluded from all future discovery cycles |
| `unsupported` | Could not be mapped to a supported template |
| `covered_by_existing_rule` | Semantically covered by an active rule; `covered_rule_id` and `overlapping_entity_ids` attached |

Approving a proposal whose rule id already belongs to a rule of a **different** template about the same device replaces that rule with the newly approved one: the new rule is enabled, a snooze held on the old one is dropped, and the response carries `replaced_template_id`. A rule of the same template under that id, or one with no device in common, is a cover, as above.

**Dry-run before approval:** Use `preview_rule_proposal` to evaluate the normalized rule against the current snapshot without registering it.

**Unsupported proposals:** If a candidate cannot be mapped, preferred handling:
1. Reject if not useful (excluded from future cycles).
2. If useful, request a new template via `.github/ISSUE_TEMPLATE/feature_rule_request.yml` — the proposals card pre-populates relevant fields.
3. After template support is added, re-approve to re-evaluate.

Unsupported proposals never acted on are automatically removed after 30 days.

### Normalization fallbacks

| Pattern | Fallback |
|---|---|
| Power sensor for a cyclical load (`fridge`, `refrigerator`, `freezer`, `compressor`) | Routes to `time_of_day_anomaly` — variance-aware per-hour threshold tolerates compressor cycling |
| Power sensor without numeric threshold (non-cyclical) | Routes to `baseline_deviation` |
| Cumulative energy sensor (`*_energy`) | Rejected with `reason_code="cumulative_energy_sensor"` — monotonically increasing counters cannot be baselined this way |
| Lock battery low | Routes to `low_battery_sensors` |
| Battery candidate whose prose is written in the home's locale (e.g. Czech "Baterie … klesla pod …") | The English low-battery signal is read from the `candidate_id` slug (e.g. `zamek_vrata_baterie_low_battery`) — matched on whole slug tokens and scoped to the battery checks only, so slug tokens can never narrow a proposal's night/occupancy coverage (and `flow` never reads as `low`). A single unambiguous `sensor.*` evidence entity without an English `battery` token (locale-named IDs like `baterie`) is promoted as the battery sensor unless it is some other recognizable sensor kind. Because that token filter is English-only, approval is the authoritative gate: each cited sensor must resolve to a live entity whose state is battery-like (`device_class: battery`, a `%` unit without another device class, or a `battery` ID token) with a numeric reading (a transiently `unavailable`/`unknown` sensor is tolerated). Sensors that fail the check are dropped from the registered rule; when none survive, the approval is refused — `not_battery_sensor` when a resolved entity is not a battery reading, `entities_unresolved` when nothing resolved — because registering anything else would false-fire the percent-threshold evaluator (a 21 °C reading is "below 40") or leave a sensor with a text state in the rule, never checked. A listed sensor that is `unavailable` or `unknown` at evaluation time is skipped and the others are still checked; a listed sensor with no state at all stops the rule and is named in a warning in the log. The log also names, once, a listed entity whose state is text that is no level (a lock's `locked`, a sensor reporting `low`/`ok`; rules approved before the approval check can hold one) and a listed sensor that has been `unavailable`, `unknown` or a non-finite reading (`nan`, `inf`, which is skipped like an unavailable sensor) for 24 hours or more, counted from its `last_changed`, which resets whenever the state changes and when Home Assistant restarts. Each sensor is named once; it is named again only after it has read a number, been taken out of the rule, or its rule has been deactivated, and after Home Assistant restarts or the integration reloads ([#1082](https://github.com/goruck/home-generative-agent/issues/1082)). Neither raises a finding. An `unavailable_sensors` rule for the sensor alerts while it is `unavailable`; for one stuck at `unknown`, an `entity_staleness` rule can alert. Slug-embedded thresholds (`…_battery_below_10`) register 10%, with an explicit percent in prose taking precedence; comma decimals ("pod 20,5 %") parse as 20.5 |
| Evidence path in the bare-bracket format `entities[sensor.foo].state` | Resolves the bracketed entity ID (known HA domains only). Index-based brackets (`entities[31].state`) still resolve nothing |
| Alarm disarmed with no occupancy signal | `alarm_state_mismatch` with `expected_presence="home"` |
| `armed_home` / `armed_night` with home presence | Rejected — these modes are designed for occupancy |
| Window/entry open duration without entity IDs | Falls back to `open_any_window_at_night_while_away` |
| Door/window candidate whose entity IDs carry no English `door`/`window`/`entry` token (locale-named IDs, e.g. Czech `okno`) | When the candidate's English text names a door or window, `binary_sensor`/`cover` evidence entities are promoted to entry sensors — word-bounded so "indoor"/"doorbell" don't match, and sensor kinds that are never door/window contacts (motion, occupancy, presence, smoke, gas, leak, battery, tamper, …) are never promoted. Lock and alarm candidates keep their original routing |
| Motion or environmental candidate whose entity IDs carry no English token (locale-named IDs, e.g. Czech `binary_sensor.chodba`, `sensor.podkrovi_teplota`) | Discovery records the device class Home Assistant reports for each motion binary sensor (`motion`) and environmental sensor (temperature, humidity, pressure, CO2, CO, particulates, air quality, moisture, illuminance) a candidate names, as `evidence_device_classes` on the stored candidate. Approval, the semantic key and the proposals card treat such a sensor as they treat one with the English word in its ID, and a motion sensor by device class is never promoted to a door or window. The model cannot set the field: whatever it sent is dropped before the recorded value is written. A motion candidate still needs "motion" in its English text; an environmental candidate needs no English text unless it states a threshold. Candidates stored before this was recorded, and sensors with no device class, are judged by name only ([#961](https://github.com/goruck/home-generative-agent/issues/961), [#962](https://github.com/goruck/home-generative-agent/issues/962)) |
| Night-time entry candidate with unknown occupancy | Routes to `open_entry_at_night` (presence-agnostic) instead of `open_entry_while_away` |
| Threshold or entry candidate citing `derived.anyone_home` with no other occupancy signal | Scopes to occupied hours — entry candidates route to the `*_when_home` template variant, threshold candidates set the `require_home` parameter — because the structured path is trusted as the model's stated intent (proposals still require approval before any rule activates). English away wording still overrides a bare positive path, so existing English candidates keep their meaning |
| Motion candidate whose evidence paths are index-based (`entities[31].state`) and so never resolve to an entity ID | Motion-named `binary_sensor` IDs written in the candidate's prose (e.g. "`binary_sensor.kitchen_motion`") are promoted as motion evidence (`binary_sensor` only — other domains would register rules whose `state=='on'` evaluator can never match), and the semantic dedup key uses the same prose fallback so an activated rule suppresses re-proposals of its candidate. Because prose is LLM output, approval resolves the IDs against live states: hallucinated names are dropped, and a candidate whose IDs all fail to resolve is refused (`entities_unresolved`) instead of registering a permanently-inert rule. A prose battery/lock/staleness/open-entry condition that resolved no matching entity keeps the candidate unsupported rather than silently dropping that predicate from the registered rule |
| Availability candidate (wording like `unavailable` / `offline` / `unreachable`) naming entry-contact or battery sensors | Routes to the unavailable-sensors templates ahead of the open-entry and low-battery branches — those evaluators match `on`/`open` states or numeric readings and can never fire on `unavailable`. Person-tracker "offline / last seen" candidates keep their `entity_staleness` routing |
| Availability candidate with incidental home wording ("presence sensors", "sensors around the home") | Routes to presence-agnostic `unavailable_sensors`. `unavailable_sensors_while_home` requires an explicit occupancy condition — the `derived.anyone_home` evidence path or phrasing like "while someone is home" — so an outage rule is not silently scoped to occupied hours |
| Compound availability pattern with per-entity predicates (e.g. `sensor.x == 'unavailable' AND binary_sensor.y == 'off'`) | Only entities the pattern explicitly compares to the literal `unavailable` state become rule targets. Entities compared to other states are dropped from the rule — the registered rule alerts on the targets' unavailability alone and does not enforce the contextual condition. A candidate with no availability target stays `unsupported` rather than registering a rule that watches for the wrong state |

### Configuring Discovery

In the Sentinel subentry:

| Option | Description |
|---|---|
| `sentinel_discovery_enabled` | Enable LLM discovery |
| `sentinel_discovery_interval_seconds` | How often discovery runs |
| `sentinel_discovery_max_records` | Maximum proposal records to keep |
| `sentinel_response_language` | Optional language (e.g. `Czech`) for the LLM-authored finding explanation shown in mobile and persistent notifications (the "Enable LLM explanations for sentinel findings" feature). Empty (default) leaves the model's native English output. For sensitive findings, enrolled person names (never the reserved `"Unknown Person"`/`"Indeterminate"` labels) are removed from the model's input before the explanation is generated, so no inflected form can bypass [`_redact_if_sensitive`](../custom_components/home_generative_agent/sentinel/notifier.py)'s exact-match redaction; the prompt additionally instructs the model to keep any names in their base (nominative) form. Several finding types render their mobile push from a deterministic English formatter that quotes exact figures and entity names rather than from the explanation. The informational ones (`appliance_power_duration`, `baseline_deviation`, `time_of_day_anomaly`, `entity_staleness`) defer to the translated explanation when a response language is set, so the mobile push matches the persistent notification, falling back to the English formatter when no usable explanation exists. The two **security** ones (`alarm_disarmed_during_external_threat`, `alarm_disarmed_open_entry`) are exempt and stay English in every case: their copy carries the camera or entry, the disarm time, and the call to action, and a model paraphrase can blur those or assert things the evidence does not support. Losing that detail matters more than the language it is written in; translating them properly needs real string templates rather than model prose. The same exemption covers every rule in the [Home Assistant security audit](#built-in-static-rules) family, and for all of these exempt types the engine skips the explainer call entirely: the model's prose would reach neither notification, so generating it would only spend tokens. The notification *chrome* — the **title** (`Security Alert` / `Home Alert` / `Home Update`), **subtitle** line, finding-type labels, the **burst-batch summary** (when more than three non-high-severity notifications fire within 60 seconds the overflow collapses into a single `"N home updates: …"` push whose header is a fixed string; each held finding's own push body is listed beneath it, so translated or deterministic per-finding text still arrives), the **daily digest**, and the permanent-snooze confirmation prompt — is a set of fixed strings assembled from counts and finding-type labels rather than model output. These follow the Home Assistant server language (**Settings → System → General**), not this setting, and are currently available in English and Czech with fallback to English for other languages or untranslated strings (contributed by [@hruba202](https://github.com/hruba202) in [#565](https://github.com/goruck/home-generative-agent/pull/565)). Discovery candidate `title`/`summary` and Sentinel Triage `decision`/`reason_code`/`summary` are **not** affected by this setting — those fields still stay in English; translating them remains a future follow-up (the structured-evidence groundwork that unblocks it landed via [#524](https://github.com/goruck/home-generative-agent/issues/524)). Away/home/night context for discovery candidates is resolved primarily from structured evidence paths (`derived.anyone_home`, `not derived.anyone_home`, `derived.is_night`) rather than English wording, so normalization, dedup, and the proposals-card preview no longer depend on English prose for that context. Mirrors `vlm_response_language`'s convention (see the VLM options docs). |
| `sentinel_daily_digest_enabled` | Enable daily push summary of the past 24 hours |
| `sentinel_daily_digest_time` | Delivery time (default `08:00:00`) |
| `sentinel_persistent_record` | Also keep each alert sent to a notify service as a Home Assistant persistent notification, in full (default off; see **Full-text record** above) |
| `sentinel_outdoor_temperature_entity` | Weather entity or outdoor temperature sensor for the temperature shown when heating or cooling explains a power finding (Advanced setup; empty, the default, uses the first weather entity; see **Heating and cooling context** above) |
| `sentinel_autonomy_level` | Level Sentinel runs at with no runtime override, 0–3 (default 1). See [Autonomy Levels](#autonomy-levels) |
| `sentinel_runtime_override_ttl_minutes` | How long a `sentinel_set_autonomy_level` override lasts (default 60, up to 43200 = 30 days) |
| `sentinel_auto_exec_canary_mode` | Dry run of automatic actions: at level 2 or 3 the alert says what Sentinel would have done; nothing is run (default off). See [Dry run of automatic actions](#dry-run-of-automatic-actions) |
| `sentinel_auto_execute_allowed_services` | The actions the dry run may report (default none). Today the only choice is `switch.turn_off` for the plugs on `sentinel_away_plugs` |
| `sentinel_auto_execute_max_actions_per_hour` | Most automatic actions in any hour, 1–60 (default 5); the dry run counts what it would have run |
| `sentinel_require_pin_for_level_increase` | Require PIN to increase the autonomy level with `sentinel_set_autonomy_level` (the Advanced setup setting does not ask for it). Saving a PIN, in Basic or Advanced setup, turns this on; to turn the PIN off, uncheck it and leave the PIN box blank. Checking it with no PIN typed or stored is refused with a request for the PIN. |
| `sentinel_area_notify_map` | Area name → notify service (e.g. `{"Garage": "notify.mobile_app_garage_tablet"}`) |
| `sentinel_camera_entry_links` | Camera entity ID → list of entry/lock entity IDs in other areas (e.g. `{"camera.driveway": ["lock.front_door"]}`) |
| `sentinel_rule_entity_exclusions` | Anomaly type (or `"*"` for all) → list of entity IDs or glob patterns excluded from that rule; exclusions under the entity's domain-mapped type or `"*"` also suppress event-driven triggering (e.g. `{"appliance_power_duration": ["sensor.ac_power"], "camera_entry_unsecured": ["camera.map_*"]}`) |
| `sentinel_appliance_power_threshold_w` | `appliance_power_duration`: power level treated as "running" (default 100 W); readings in any HA power unit are normalized to watts before comparison |
| `sentinel_appliance_duration_min` | `appliance_power_duration`: continuous minutes above the threshold before alerting (default 60) |
| `sentinel_away_plugs` | `plug_on_while_away`: the `switch` entities to watch while everyone is away (default: none, which turns the rule off). Entries of another domain are ignored. A Basic setup re-run keeps the list |
| `sentinel_away_plug_delay_min` | `plug_on_while_away`: minutes everyone must have been away before a listed plug that is on is reported (default 10, 1 to 240) |
| `sentinel_network_enabled` | Master switch for the [Home Assistant & network security](#home-assistant--network-security) rules and the snapshot's `network` section (default `true`) |
| `sentinel_network_offline_device_min` | `security_device_unavailable`: minutes a lock, alarm panel, or camera may be `unavailable` before alerting (default 30) |
| `sentinel_network_unknown_device_grace_min` | `network_unknown_device_joined`: minutes a client new to the device inventory must stay on the network before alerting (default 5; 0 alerts on first sight) |
| `sentinel_network_guest_idle_days` | `network_guest_network_idle`: days the guest Wi-Fi may sit enabled with no guest connected before alerting (default 7) |
| `sentinel_network_audit_share_details` | Whether the `audit_home_security` tool hands the conversation model the findings' details (default on). Off: the model gets a deterministic digest (counts, severities, fixed titles, checks not run) and the full report is posted as a persistent notification |
| `sentinel_ha_token_stale_days` | `ha_long_lived_token_stale`: age in days past which a long-lived access token is reported (default 90) |
| `sentinel_auth_ip_retention_days` | How long a pseudonymized token address stays in the auth inventory (default 90); the inventory keeps at most 20 addresses per token |
| `audit_hot_max_records` | Max records in local hot store (default 500) |

Discovery and baseline both require `sentinel_enabled` to be `true`. Discovery, triage and explanations run on the **Sentinel Model** feature's model when one is set up under **+ Setup** (a small model, or a second Ollama server, so Sentinel's calls never share a GPU with voice and chat, [#866](https://github.com/goruck/home-generative-agent/issues/866)), and on the Conversation model otherwise; the admission gates, the per-run limit and the gap follow that model's deployment, and do not apply to a Sentinel Model on servers of its own ([#877](https://github.com/goruck/home-generative-agent/issues/877)).

---

## Services Reference

| Service | Description |
|---|---|
| `home_generative_agent.get_discovery_records` | Fetch discovery records |
| `home_generative_agent.trigger_sentinel_discovery` | Run one discovery cycle immediately |
| `home_generative_agent.promote_discovery_candidate` | Promote a candidate to a proposal draft |
| `home_generative_agent.get_proposal_drafts` | Fetch proposal drafts |
| `home_generative_agent.preview_rule_proposal` | Dry-run evaluate a proposal against current snapshot |
| `home_generative_agent.approve_rule_proposal` | Approve and register a proposal |
| `home_generative_agent.reject_rule_proposal` | Reject a proposal |
| `home_generative_agent.get_dynamic_rules` | List active dynamic rules |
| `home_generative_agent.deactivate_dynamic_rule` | Deactivate a dynamic rule |
| `home_generative_agent.reactivate_dynamic_rule` | Reactivate a dynamic rule |
| `home_generative_agent.patch_dynamic_rule` | Merge a partial params dict into an existing dynamic rule without removing it. Supply `rule_id` and a `params` object containing only the keys to update. Use this to repair a defective rule in-place (e.g. correct a wrong entity ID) after the discovery normalization code has been fixed. |
| `home_generative_agent.get_audit_records` | Fetch audit records |
| `home_generative_agent.sentinel_set_autonomy_level` | Admin-only; applies a TTL-bounded runtime override. Requires PIN if `sentinel_require_pin_for_level_increase` is enabled or a level-increase PIN is stored. |
| `home_generative_agent.sentinel_get_baselines` | Return raw baseline statistics for all tracked entities |
| `home_generative_agent.sentinel_reset_baseline` | Delete baseline data for one entity or all (omit `entity_id` to reset all); a network counter id such as `network.client.3fa2c1b0.data_up_day_bytes` is accepted too |
| `home_generative_agent.sentinel_reset_auth_inventory` | Admin-only. Clear the persistent user/token inventory behind `ha_new_admin_or_token`; the next run records the current state as known without alerting |
| `home_generative_agent.run_network_audit` | Run the Home Assistant & network security rules now and return `status`, `findings` (severity-ordered, each with `summary`, `suggested_actions`, `triggering_entities`, `evidence`), `checks_run`, `checks_not_run` (rule → reason), `capabilities`, `missing_capabilities`, `notes`, `privacy_notes`, and `inventory` (trusted / untrusted device counts by protocol). Read-only; the same report backs the agent's `audit_home_security` tool |
| `home_generative_agent.sentinel_get_network_inventory` | List the radio devices and router clients in the device inventory with first/last seen and trust flag, plus counts |
| `home_generative_agent.sentinel_trust_network_device` | Admin-only. Mark inventory devices as recognized: `device_id` (Home Assistant devices, one or more) and/or `device_key` (inventory keys such as `router:3fa2c1b0`, for router clients without a Home Assistant device) |
| `home_generative_agent.sentinel_untrust_network_device` | Admin-only. Mark inventory devices as not recognized (same fields) |
| `home_generative_agent.sentinel_reset_network_inventory` | Admin-only. Clear the device inventory; the next run records paired devices and router clients as known without alerting |

Common response fields: `status`, `candidate_id`, `rule_id`, `template_id`, `covered_rule_id`, `reason_code`, `details`, `would_trigger`, `matching_entity_ids`, `findings`, `overlapping_entity_ids`, `records`, `enabled`.

---

## Health Sensor

Sentinel registers `sensor.sentinel_health`, updated after every detection run.

| State | Meaning |
|---|---|
| `ok` | Sentinel enabled and running normally |
| `degraded` | LLM calls consecutively deferred for more than 300 s (edge deployment under sustained load), or a model provider stopped answering (see `stalled_model_providers`) |
| `disabled` | Sentinel not configured (`stalled_model_providers` is still shown) |

<details>
<summary>Full attribute reference</summary>

| Attribute | Description |
|---|---|
| `last_run_start` | UTC ISO 8601 timestamp when the last run started |
| `last_run_end` | UTC ISO 8601 timestamp when the last run ended |
| `run_duration_ms` | Last run duration in milliseconds |
| `active_rule_count` | Number of active rules evaluated (static rules skipped by capability gating are not counted) |
| `inactive_rules` | Static rules skipped on the last run because the snapshot lacked a capability they need, as `{rule_id: [missing capability paths]}` — see [Home Assistant & network security](#home-assistant--network-security) |
| `inactive_rule_count` | Number of entries in `inactive_rules` |
| `network_capabilities` | Capability paths the last snapshot's `network` section provided (e.g. `network.ha_security.admin_user_count`) |
| `owed_change_alerts` | Change alerts still owed (seen at autonomy level 0 or held back, not yet told), as `{kind: count}`: devices, clients or accounts for those kinds, changes for a public IP or port mappings; empty when none are owed |
| `owed_rules_idle_days` | For an owed kind whose rule has not been running: on how many days Sentinel ran without it, as `{kind: days}`. Its alerts wait, and are told once the rule runs |
| `stalled_model_providers` | Model providers that stopped answering (3 timeouts in a row) and are skipped until a probe gets an answer, each as `{provider, stalled_since, consecutive_timeouts, last_probe, probe_rounds_skipped}` (rounds not sent because chat or video held the GPU); empty when every provider answers. See [Provider Fallbacks](configuration.md#provider-fallbacks) |
| `sentinel_admission_degraded` | `true` when LLM calls deferred for more than 300 s |
| `sentinel_admission_degraded_category` | Category (`triage`, `discovery`, `explain`) that last triggered degraded, or `null` |
| `sentinel_admission_consecutive_deferrals` | Consecutive times LLM admission was denied |
| `sentinel_admission_starved_for_s` | Seconds since the last successful LLM run |
| `triage_calls_last_run` | Findings the last run sent to the triage model |
| `triage_passed_through_last_run` | Findings the last run passed through untriaged: past the run's limit (`triage_cap`), or chat held the model (`triage_deferred`) |
| `trigger_source_breakdown` | Rolling 24-hour counts: `{poll: N, event: N, on_demand: N}` |
| `discovery_candidates_generated` | Total candidates returned by LLM in the most recent cycle |
| `discovery_candidates_novel` | Candidates that passed deduplication |
| `discovery_candidates_deduplicated` | Candidates dropped as duplicates |
| `discovery_proposals_approved_24h` | Proposals approved by the operator in the past 24 hours |
| `discovery_unsupported_ttl_expired` | Unsupported proposals whose TTL expired |
| `triggers_coalesced` | Cumulative events merged into an existing queued trigger |
| `triggers_dropped_incoming` | Cumulative triggers dropped on arrival because the queue was full of triggers that matter more. Plug-rule triggers are the first to be dropped; the next poll covers them |
| `triggers_dropped_queued` | Cumulative lower-priority queued triggers evicted |
| `triggers_ttl_expired` | Cumulative queued triggers discarded past TTL |
| `triggers_excluded` | Cumulative event triggers suppressed by user entity exclusions (see [Per-entity rule exclusions](#per-entity-rule-exclusions)) |
| `findings_count_by_severity` | Count by severity: `{low: N, medium: N, high: N}` |
| `triage_suppress_rate` | Percentage of the findings the triage model decided on that it suppressed (null if none); findings that passed through untriaged, timed out or failed are not counted |
| `auto_exec_count` | Number of autonomous execution attempts |
| `auto_exec_failures` | Number of autonomous execution errors |
| `action_success_rate` | Overall action success rate (null if no actions recorded) |
| `user_override_rate` | Percentage of user-visible findings that received a user response |
| `false_positive_rate_14d` | Percentage of user-visible findings in the last 14 days marked false positive |
| `baseline_entity_count` | Total entities with at least one baseline record |
| `baseline_fresh_count` | Entities whose baseline was updated within the freshness threshold |
| `baseline_stale_count` | Entities whose baseline exists but is older than the freshness threshold |
| `baseline_rules_waiting` | Active baseline rules whose entity has not yet reached `sentinel_baseline_min_samples` |
| `baseline_last_update` | UTC ISO 8601 timestamp of the most recent baseline write |
| `learned_suppressions_active` | Distinct `{rule_type}:{entity_id}` pairs with learned cooldown multipliers |

</details>

**Example Lovelace Markdown card:**

```yaml
type: markdown
content: |
  ## Sentinel Health
  **State:** {{ states('sensor.sentinel_health') }}

  **Last run:** {{ state_attr('sensor.sentinel_health', 'last_run_start') or '—' }}
  **Duration:** {{ state_attr('sensor.sentinel_health', 'run_duration_ms') or '—' }} ms
  **Active rules:** {{ state_attr('sensor.sentinel_health', 'active_rule_count') or '—' }}

  **Trigger drops (incoming / queued / TTL):**
  {{ state_attr('sensor.sentinel_health', 'triggers_dropped_incoming') or 0 }} /
  {{ state_attr('sensor.sentinel_health', 'triggers_dropped_queued') or 0 }} /
  {{ state_attr('sensor.sentinel_health', 'triggers_ttl_expired') or 0 }}

  **Findings (low / med / high):**
  {% set sev = state_attr('sensor.sentinel_health', 'findings_count_by_severity') or {} %}
  {{ sev.get('low', 0) }} / {{ sev.get('medium', 0) }} / {{ sev.get('high', 0) }}

  **Action success rate:** {{ state_attr('sensor.sentinel_health', 'action_success_rate') or '—' }}%
  **False positive rate (14d):** {{ state_attr('sensor.sentinel_health', 'false_positive_rate_14d') or '—' }}%

  **Baselines (fresh / stale / total):**
  {{ state_attr('sensor.sentinel_health', 'baseline_fresh_count') or 0 }} /
  {{ state_attr('sensor.sentinel_health', 'baseline_stale_count') or 0 }} /
  {{ state_attr('sensor.sentinel_health', 'baseline_entity_count') or 0 }}
  {% if state_attr('sensor.sentinel_health', 'baseline_rules_waiting') %}
  **Rules waiting for baseline:** {{ state_attr('sensor.sentinel_health', 'baseline_rules_waiting') }}
  {% endif %}
  **Baseline last updated:** {{ state_attr('sensor.sentinel_health', 'baseline_last_update') or '—' }}
```

---

## Proposals Dashboard Card

The `custom:hga-proposals-card` card drives the full review flow:

- Discovery candidates (with dedupe reasons)
- Proposal drafts (pending)
- Proposal history
- Promote to draft, preview before approval, approve/reject
- Deactivate/reactivate controls for approved rules
- "Request New Template" shortcut that opens a prefilled GitHub issue form

The card's own labels follow the Home Assistant profile language (English and Czech today; any other language shows English). Candidate titles and summaries are shown as the discovery model wrote them, untranslated, and the GitHub rule-request prefill stays English.

HGA loads the card itself. Add it to a dashboard:

```yaml
type: custom:hga-proposals-card
title: Sentinel Proposals
```

> If the card shows as unknown, hard-refresh the browser. If you added an `/hga-card/...` or `/hga-enroll-card/...` entry under **Settings → Dashboards → Resources**, remove it after updating: a cached copy of the old file can otherwise load first and bring back the old card.

---

## Troubleshooting

- **Card UI looks unchanged after update** — you are likely serving cached JS. Bump the query string on the Lovelace resource URL.
- **Similar candidates keep reappearing** — inspect `dedupe_reason` and `filtered_candidates` in discovery records. After upgrading to v3.25.0, a previously seen candidate may be re-proposed once while its stored dedup key migrates to the structured evidence form (see [Structured occupancy and night context](#structured-occupancy-and-night-context)); it dedups normally afterwards.
- **Proposal appears duplicate** — check logs for `Rule registry ignored duplicate rule ...` or `... covered_by_existing_rule ...`.
- **Existing stored proposal drafts** — statuses update when proposals are re-processed; they are not auto-migrated.
- **llama-server embeddings** — OpenAI-compatible base URLs are normalized to include `/v1`, so embedding requests reach llama-server's OpenAI-format `/v1/embeddings` endpoint (start that instance with `--embeddings`). Assign the embedding provider explicitly via the **Embeddings** feature in **+ Setup** — chat and embedding providers can be different, e.g. llama-server for chat and a dedicated llama-server or Ollama (`mxbai-embed-large`) for embeddings. If you see `Memory semantic search failed — embedding endpoint returned an incompatible response` in the logs, the agent has fallen back to recency-based memory retrieval; check the embedding server's response format.
