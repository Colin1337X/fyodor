package ai.fyodor.remote;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.json.JSONArray;
import org.json.JSONObject;

/** Runs the APK's actual Java transport against a local test gateway, without an Android VM. */
public final class RemoteSmoke implements RemoteClient.Listener {
    private final RemoteClient remote = new RemoteClient(Executors.newSingleThreadExecutor(), this);
    private final CountDownLatch complete = new CountDownLatch(1);
    private int stage;
    private String id;

    public static void main(String[] args) throws Exception {
        for (String invalid : new String[] {"ws://localhost/ws", "http://localhost", "wss://example.org/?token=x",
                "wss://user@example.org/ws", "wss://example.org/private", "wss://example.org:0/ws"}) {
            try { RemoteClient.endpoint(invalid); throw new AssertionError("Invalid address accepted"); }
            catch (IllegalArgumentException ok) { }
        }
        RemoteSmoke test = new RemoteSmoke();
        test.remote.connect(args[0], System.getenv("TEST_REMOTE_TOKEN"));
        if (!test.complete.await(12, TimeUnit.SECONDS)) System.exit(1);
        test.remote.close();
        System.exit(0);
    }
    private String chat(String text) {
        return remote.chat("1", new JSONArray().put(new JSONObject().put("role", "user").put("content", text)), 128);
    }
    public void onReady() { id = remote.models(); }
    public void onDisconnect(String reason) { System.err.println(reason); System.exit(1); }
    public void onMessage(JSONObject event) {
        if (!id.equals(event.getString("id"))) throw new AssertionError("Wrong request ID");
        String type = event.getString("type");
        if (stage == 0 && type.equals("done")) {
            if (event.getJSONObject("data").getJSONArray("data").length() != 2) throw new AssertionError();
            id = chat("hello");
        } else if (stage == 1 && type.equals("data")) {
            String delta = event.getJSONObject("data").getJSONArray("choices")
                .getJSONObject(0).getJSONObject("delta").getString("content");
            if (!delta.equals("Hello 🐆")) throw new AssertionError("Invalid stream content");
        } else if (stage == 2 && type.equals("done")) id = chat("stop");
        else if (stage == 3 && type.equals("data")) remote.cancel(id);
        else if (stage == 4 && type.equals("error") && event.getInt("status") == 499) complete.countDown();
        else throw new AssertionError("Unexpected event at stage " + stage);
        ++stage;
    }
}
