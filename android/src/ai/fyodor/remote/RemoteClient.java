package ai.fyodor.remote;

import java.net.URI;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;
import javax.net.ssl.SSLException;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;

/** All state changes are serialized by the activity's UI executor. */
final class RemoteClient {
    interface Listener {
        void onReady();
        void onMessage(JSONObject message);
        void onDisconnect(String reason);
    }

    private final OkHttpClient client = new OkHttpClient.Builder()
        .connectTimeout(12, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.SECONDS)
        .pingInterval(30, TimeUnit.SECONDS)
        .followRedirects(false).followSslRedirects(false).build();
    private final Listener listener;
    private final Executor ui;
    private WebSocket socket;
    private boolean ready;
    private String pendingToken;
    private long nextId;

    RemoteClient(Executor ui, Listener listener) {
        this.ui = ui;
        this.listener = listener;
    }

    static String endpoint(String address) {
        URI uri = URI.create(address.trim());
        String path = uri.getRawPath();
        if (!"wss".equalsIgnoreCase(uri.getScheme()) || uri.getHost() == null ||
            uri.getRawUserInfo() != null || uri.getRawQuery() != null || uri.getRawFragment() != null ||
            uri.getPort() > 65535 || uri.getPort() == 0 ||
            !(path.isEmpty() || path.equals("/") || path.equals("/ws"))) {
            throw new IllegalArgumentException("Expected a secure Fyodor server address.");
        }
        return "wss://" + uri.getRawAuthority() + "/ws";
    }

    void connect(String address, String token) {
        Request request = new Request.Builder().url(endpoint(address)).build();
        close();
        pendingToken = token;
        socket = client.newWebSocket(request, new WebSocketListener() {
            @Override public void onOpen(WebSocket ws, Response response) {
                ui.execute(() -> {
                    if (ws != socket) return;
                    String credential = pendingToken;
                    pendingToken = null;
                    try {
                        send(new JSONObject().put("type", "auth").put("token", credential));
                    } catch (JSONException e) { fail("Unable to authenticate."); }
                });
            }

            @Override public void onMessage(WebSocket ws, String text) {
                ui.execute(() -> {
                    if (ws != socket) return;
                    try {
                        JSONObject message = new JSONObject(text);
                        if (ready) listener.onMessage(message);
                        else if ("ready".equals(message.optString("type"))) {
                            ready = true;
                            listener.onReady();
                        } else fail("Authentication failed. Check the server token.");
                    } catch (JSONException e) { fail("The server sent an invalid response."); }
                });
            }

            @Override public void onClosing(WebSocket ws, int code, String reason) {
                ui.execute(() -> {
                    if (ws == socket) fail(ready ? "The server closed the connection." :
                        "Connection refused. Check the server and token.");
                });
            }

            @Override public void onFailure(WebSocket ws, Throwable error, Response response) {
                ui.execute(() -> {
                    if (ws == socket) fail(error instanceof SSLException ?
                        "TLS verification failed. Check your server certificate and hostname." :
                        "Could not reach Fyodor. Check the address and network.");
                });
            }
        });
    }

    String models() throws JSONException {
        String id = "models-" + (++nextId);
        return send(new JSONObject().put("id", id).put("method", "GET").put("path", "/v1/models")) ? id : null;
    }

    String chat(String model, JSONArray messages, int maxTokens) throws JSONException {
        String id = "chat-" + (++nextId);
        JSONObject body = new JSONObject().put("model", model).put("messages", messages)
            .put("stream", true).put("max_tokens", maxTokens);
        JSONObject request = new JSONObject().put("id", id).put("method", "POST")
            .put("path", "/v1/chat/completions").put("body", body);
        return send(request) ? id : null;
    }

    void cancel(String id) {
        try { send(new JSONObject().put("type", "cancel").put("id", id)); }
        catch (JSONException e) { fail("Unable to cancel."); }
    }

    private boolean send(JSONObject message) {
        if (socket != null && socket.send(message.toString())) return true;
        fail("The connection was lost.");
        return false;
    }

    private void fail(String reason) {
        close();
        listener.onDisconnect(reason);
    }

    void close() {
        ready = false;
        pendingToken = null;
        WebSocket previous = socket;
        socket = null;
        if (previous != null && !previous.close(1000, "Disconnected")) previous.cancel();
    }
}
