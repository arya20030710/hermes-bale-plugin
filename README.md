# Hermes Bale Plugin

Full-featured Bale (بله) messenger adapter for Hermes Agent.

## Features

- ✅ Send/receive messages
- ✅ Send photos, videos, documents, audio, voice
- ✅ Typing indicator (sendChatAction)
- ✅ Inline keyboard for approvals
- ✅ Markdown formatting support
- ✅ Table conversion (Unicode box drawing)
- ✅ Error handling and retry logic

## Installation

```bash
# Clone the repo
git clone https://github.com/arya20030710/hermes-bale-plugin.git

# Copy to Hermes plugins directory
cp -r hermes-bale-plugin/* /usr/local/lib/hermes-agent/plugins/platforms/bale/

# Restart Hermes gateway
hermes gateway restart
```

## Configuration

Add to your `.env` file:

```
BALE_BOT_TOKEN=your_bot_token_here
```

## API Reference

Bale Bot API: https://tapi.bale.ai

## License

MIT
