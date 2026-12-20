# Tavern

Open **Tavern** in the sidebar. Choose a text model in **Models** or set up a provider in **Settings**. Open **Characters**, pick Mira Vale and ask about the Nightjar to try the built-in mountain mystery.

## Play a scene

- **Characters** lets you pick a character, create one or import a card. **Edit card** sets the personality, scenario, example dialogue, opening and alternate openings. Choose **Start new chat** to use a changed opening.
- **Personas** sets who you play in this chat. Editing a persona changes its description in every chat that uses it.
- Add another character with **+** beside their name. Use **Next speaker** in the chat header to choose who replies. Group turns are manual.
- Press **Enter** to send, **Shift+Enter** for a new line and **Escape** to dismiss an editor or panel. Use **Tab** to reach controls and **Space** to activate buttons. Put actions between asterisks, as in `*I turn the dial.*`
- Swipe horizontally or use the arrows below a reply to switch versions. Moving past the last version of the latest reply requests a new one. **Regenerate** and **Continue** keep the previous version. **Stop** retains any text already received.
- Use a message’s pencil to edit its selected version. **Branch here** copies the conversation through that message into a separate chat. **Chats** lists saved conversations and lets you rename or delete them.

## Shape the reply

**Generation** offers Balanced, Creative and Focused presets plus one custom preset. Adjust temperature, top P, top K, reply tokens and the history limit. The limit counts messages, so a long card and short chat can still fill a small model’s context. Reduce history, shorten the card or choose a larger context if that happens.

**World info** belongs to the selected character. Enter comma-separated keys to match recent messages or choose **Always include**. Secondary keys, case matching and recursive scans are optional. Lore budgets estimate four characters per token. **Author’s note** belongs to the chat. Set its insertion interval in user turns and depth in messages. Depth zero places it after the latest message.

Use `{{char}}` and `{{user}}` for names. In a card’s system prompt, `{{original}}` includes Tavern’s default roleplay instructions. **Preview prompt** shows the current context without the unsent draft.

## Composer commands

| Command | Effect |
| --- | --- |
| `/help` | Show the command list |
| `/sys Dawn breaks.` | Add narration |
| `/as All aboard!` | Add the character’s line |
| `/send I wait.` | Add your line without requesting a reply |
| `/note Keep the mood quiet.` | Set the author’s note. Use `/note` alone to clear it |
| `/continue` or `/regenerate` | Extend or replace the latest character reply as a new swipe |
| `/impersonate` | Draft your next line for review in the composer |
| `/new` | Start a fresh chat with this cast |

## Save, share and customize

Tavern saves locally in this browser or desktop profile. Clearing site data removes it. Export important items before switching profiles or if storage fills up. Imports are limited to 12 MiB per file.

- **Characters** imports JSON or PNG character cards. **Edit card** exports Character Card V2 JSON or PNG with embedded card data. Sharing a PNG also shares the prompt and lorebook.
- **World info** imports and exports JSON. Import appends entries, up to 1,000 per character.
- **Chats** imports and exports JSONL transcripts with swipe choices. Export cards separately.

Native local generation stays on this computer. With a hosted provider, the selected endpoint receives prompt text including character instructions, persona, matching lore, notes and the included conversation. Review imported instructions before sending. Tavern does not invoke agent tools.

Choose **Backdrop** for scenery, a local image or message size. Under **Settings → Appearance → Customize appearance**, choose text and code fonts with a live preview. Inter, Atkinson Hyperlegible Next, Nunito, Lora, JetBrains Mono and Fira Code include offline Latin fonts.
