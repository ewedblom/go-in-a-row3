# Go in Row

A real-time, online two-player board game that mixes **Go** mechanics with a
**connect-five** win condition. Play on a 13×13 board: place stones, capture
your opponent's groups by surrounding them, respect the Ko rule and the
no-suicide rule — and be the first to line up **five stones in a row**
(horizontally, vertically, or diagonally).

Built as a small full-stack app — a Node.js + Socket.IO game server and a React
client — and deployed on [Railway](https://railway.app).

## Gameplay

- **Board:** 13×13 grid.
- **Players:** exactly 2 (Player 1 and Player 2), turn-based.
- **Win condition:** first player to get **5 in a row** wins.
- **In-game actions:** resign, offer a draw, or ask for a takeback of your
  last move (draws and takebacks must be accepted by the opponent).
- **Go mechanics:**
  - **Capture** — a stone or connected group with no remaining liberties is
    captured and removed from the board.
  - **No suicide** — you may not play a move that would leave your own stone
    with no liberties (unless it captures).
  - **Ko rule** — you may not immediately recapture to recreate the previous
    board position.

## Tech stack

| Layer      | Technology                                        |
| ---------- | ------------------------------------------------- |
| Server     | Node.js, Express, [Socket.IO](https://socket.io)  |
| Client     | React 18, React Router, styled-components         |
| Realtime   | WebSockets via Socket.IO (rooms, lobby, chat)     |
| Deployment | Railway (Nixpacks, Node 22)                       |

The server manages game rooms, validates moves through a `GoInRowEngine`, and
broadcasts synchronized game state to connected clients. In production it also
serves the built React client as static files.

## Getting started

### Prerequisites

- Node.js 20+ (22 recommended)
- npm

### Install

```bash
# From the repo root — installs both server and client workspaces
npm run install:all
```

### Run locally

Start the server and client in two terminals:

```bash
# Terminal 1 — game server (defaults to port 8080)
npm run dev:server

# Terminal 2 — React client (http://localhost:3000)
npm run dev:client
```

Then open http://localhost:3000, pick a username, create or join a room, and
play.

### Environment variables

Copy the examples and adjust as needed:

```bash
cp server/.env.example server/.env
cp client/.env.example client/.env
```

- `server/.env` — `PORT`, `CLIENT_URL` (CORS origin), `NODE_ENV`.
- `client/.env` — `REACT_APP_SERVER_URL` (the game server URL; defaults to
  `http://localhost:8080`). On Railway this is provided by the deployment
  environment.

## Deployment

The repo is configured for [Railway](https://railway.app):

- `railway.json` — build (Nixpacks) and deploy config, with a health check.
- `nixpacks.toml` — pins Node 22, runs `npm run build`, then `npm start`.

The production build compiles the React client and the Node server serves it
alongside the Socket.IO endpoint. A health check is exposed at `/health`.

The `deployment` branch is the branch tracked by Railway.

## Project layout

```
go-in-row/
├── server/                     # Node.js + Socket.IO game server
│   └── src/
│       ├── index.js            # Express + Socket.IO entry point
│       ├── game/
│       │   ├── GameEngine.js       # Abstract game-engine base class
│       │   ├── GoInRowEngine.js    # Go-in-Row rules (capture, Ko, 5-in-a-row)
│       │   └── GameRegistry.js     # Registry of available game types
│       └── socket/                 # Socket.IO event + game handlers
├── client/                     # React client
│   └── src/
│       ├── components/
│       │   ├── games/GoInRowBoard.js   # Board rendering + interaction
│       │   ├── Lobby.js / GameRoom.js  # Lobby, room, chat UI
│       │   └── ...
│       └── contexts/               # Auth + Socket React contexts
├── railway.json                # Railway deployment config
├── nixpacks.toml               # Nixpacks build config
└── package.json                # Root workspace (server + client)
```

## Development notes

- `BOT_PLAN.md` — design notes for an AI opponent (work in progress).
- `prd.md` — the original product-requirements document this project grew from.
- Earlier experimental code (a Python/FastAPI backend, alternate frontends,
  and ML experiments) has been removed from `main`; it lives on in older
  branches such as `model-showdown` and `AI`.

## License

[MIT](LICENSE) © hjulaxel
