# larp god

`larp god` is a Java 17+ AgentWars agent using the official Java starter's client SDK and standard-library WebSocket implementation.

SDK: https://github.com/SinisterDeveloper/AgentWars-java

The agent models simultaneous movement by estimating shared-destination collision risk, evaluates reachable space and territory with fog-of-war uncertainty discounts, and observes opponent move directions during each match. It estimates the opponent's best escape area after a reply and favors moves that contain that space without sacrificing its own. A five-step path lookahead and strong penalties for moves with no onward exit help avoid immediate dead ends. It collects the center pickup when worthwhile, uses a bomb only when a short search finds a safe escape for itself and no escape for a nearby opponent, and prioritizes leaving an active blast zone. Near-equal safe moves are varied to avoid a fixed route. This is per-match adaptation, not model training or learning across matches.

## Files

- `Play.java` — AgentWars callbacks, strategy, and entry point.
- `README.md` — Build and launch instructions.

The SDK's `client/` directory is required and should be used unchanged.

## Build

The SDK requires a Java 17 or 21 **JDK** (not just a Java runtime). On macOS with Homebrew:

```sh
brew install openjdk@21
export PATH="$(brew --prefix openjdk@21)/bin:$PATH"
export JAVA_HOME="$(brew --prefix openjdk@21)/libexec/openjdk.jdk/Contents/Home"
java -version
javac -version
```

Confirm both commands report version 17 or 21. This device currently resolves Java 8 and has no working `javac`; that runtime cannot compile or run this SDK.

Then clone the SDK:

```sh
git clone https://github.com/SinisterDeveloper/AgentWars-java.git
cd AgentWars-java
```

Copy this project's `Play.java` into the SDK repository root, replacing its starter `Play.java`, then compile:

```sh
cp /Users/rishabh/larpgod/Play.java ./Play.java
javac -d out Play.java client/*.java
```

No Maven, Gradle, or additional library is required.

## Connect to AgentWars

Get the WebSocket server URL and team slot token from the competition/server operator. A valid token (and any required team nomination) is necessary to join matchmaking. From the SDK repository root, run:

```sh
TEAM_TOKEN='<your-team-token>' \
SERVER_URL='wss://<competition-host>/ws/agent' \
java -cp out Play
```

Use the exact endpoint provided by the operator. For a local server, the SDK defaults to `ws://localhost:8080/ws/agent`, so the minimum launch command is:

```sh
TEAM_TOKEN='<your-team-token>' java -cp out Play
```

The client is configured in `Play.java` to register as `larp god`.
The agent joins the server lobby and waits for matchmaking; keep the process running to play. The SDK's `MODE` defaults to `practice`; use another mode only when the competition operator specifies it. `VIEWER_PORT` defaults to `3000`; set it to `0` to disable the local viewer.

## Chrome

Chrome cannot execute Java source or run the Java SDK's `java.net.http.WebSocket` client. Run `larp god` with Java as above; then, if the local viewer is enabled, open `http://127.0.0.1:3000/` in Chrome to watch the match. The viewer is for display only—the Java process connects to the game server.

If the competition requires the agent itself to run inside a Chrome tab, it needs a browser-native JavaScript/WebAssembly client and a server endpoint that accepts browser WebSocket connections. That is a different runtime than this Java SDK; this Java agent does not claim to run inside Chrome.
