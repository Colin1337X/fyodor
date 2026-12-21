package ai.fyodor.remote;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Insets;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputFilter;
import android.text.InputType;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.PopupMenu;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import java.util.ArrayList;
import java.util.LinkedList;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Native WSS chat client. Credentials are never placed in preferences or saved view state. */
public final class MainActivity extends Activity implements RemoteClient.Listener {
    private static final String RELEASES = "https://github.com/Colin1337X/fyodor/releases/latest";
    private static final int BG = 0xfff3f7fc, INK = 0xff172b46, MUTED = 0xff536783;
    private static final int BLUE = 0xff216acc, PALE = 0xffe6effd, WHITE = 0xffffffff;
    private static final int GREEN = 0xff1b7550, RED = 0xffb3313e, LINE = 0xffd4deec;
    private static final int FULL = -1, WRAP = -2;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final RemoteClient remote = new RemoteClient(this::runOnUiThread, this);
    private final ArrayList<String> models = new ArrayList<>();
    private final LinkedList<JSONArray> conversations = new LinkedList<>();
    private final Runnable timeout = () -> {
        remote.close();
        onDisconnect("Connection timed out. Check the server address and token.");
    };
    private SharedPreferences prefs;
    private LinearLayout root, transcript;
    private ScrollView viewport;
    private TextView status, reply;
    private EditText address, secret, composer;
    private Button connect, modelButton, send, menu;
    private CheckBox save;
    private String endpoint, model, listId, chatId;
    private boolean remember, stopping;
    private int limit;
    private JSONArray chat = new JSONArray();
    private final StringBuilder response = new StringBuilder();

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        // Prevent screenshots and task-switcher previews from exposing credentials or chat text.
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
        prefs = getSharedPreferences("remote", MODE_PRIVATE);
        limit = prefs.getInt("limit", 512);
        root = column();
        root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((view, window) -> {
            int top = 0, bottom = 0, left = 0, right = 0;
            if (Build.VERSION.SDK_INT >= 30) {
                Insets insets = window.getInsets(WindowInsets.Type.systemBars() |
                    WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                top = insets.top; bottom = insets.bottom;
                left = insets.left; right = insets.right;
            }
            // Keep the writing column readable on tablets and in landscape.
            int margin = Math.max(dp(16), (getResources().getDisplayMetrics().widthPixels - dp(680)) / 2);
            view.setPadding(Math.max(left, margin), top + dp(8), Math.max(right, margin), bottom + dp(12));
            return window;
        });
        if (Build.VERSION.SDK_INT >= 30) getWindow().setDecorFitsSystemWindows(false);
        setContentView(root);
        connectionScreen(null);
    }

    @Override protected void onDestroy() {
        handler.removeCallbacksAndMessages(null);
        remote.close();
        super.onDestroy();
    }

    private int dp(int value) { return Math.round(value * getResources().getDisplayMetrics().density); }
    private LinearLayout column() {
        LinearLayout view = new LinearLayout(this);
        view.setOrientation(LinearLayout.VERTICAL);
        return view;
    }
    private LinearLayout row() {
        LinearLayout view = new LinearLayout(this);
        view.setGravity(Gravity.CENTER_VERTICAL);
        return view;
    }
    private void add(LinearLayout parent, View child, int width, int height, float weight, int gap) {
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(width, height, weight);
        if (parent.getOrientation() == LinearLayout.VERTICAL) params.topMargin = dp(gap);
        else params.setMarginStart(dp(gap));
        parent.addView(child, params);
    }
    private void add(LinearLayout parent, View child, int gap) { add(parent, child, FULL, WRAP, 0, gap); }
    private GradientDrawable rounded(int fill, int radius, boolean edge) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(fill);
        shape.setCornerRadius(dp(radius));
        if (edge) shape.setStroke(dp(1), LINE);
        return shape;
    }
    private TextView text(String value, int size, int color, boolean strong) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(size);
        view.setTextColor(color);
        view.setLineSpacing(dp(2), 1);
        if (strong) view.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        return view;
    }
    private EditText field(String hint, int type, int length) {
        EditText view = new EditText(this);
        view.setHint(hint);
        view.setHintTextColor(MUTED);
        view.setTextColor(INK);
        view.setTextSize(16);
        view.setSingleLine(true);
        view.setInputType(type);
        view.setMinHeight(dp(50));
        view.setPadding(dp(14), dp(12), dp(14), dp(12));
        view.setFilters(new InputFilter[]{new InputFilter.LengthFilter(length)});
        view.setBackground(rounded(WHITE, 15, true));
        view.setSaveEnabled(false);
        view.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        return view;
    }
    private Button action(String label, boolean primary, Runnable run) {
        Button button = new Button(this);
        button.setText(label);
        button.setAllCaps(false);
        button.setTextSize(15);
        button.setTextColor(primary ? WHITE : BLUE);
        button.setMinWidth(dp(64));
        button.setMinimumWidth(dp(64));
        button.setMinHeight(dp(48));
        button.setPadding(dp(14), dp(8), dp(14), dp(8));
        button.setBackground(rounded(primary ? BLUE : WHITE, 16, !primary));
        button.setOnClickListener(view -> run.run());
        return button;
    }
    private void enable(View button, boolean enabled) {
        button.setEnabled(enabled);
        button.setAlpha(enabled ? 1f : .5f);
    }
    private ImageView logo(int size) {
        ImageView image = new ImageView(this);
        image.setImageResource(R.mipmap.ic_launcher);
        image.setLayoutParams(new LinearLayout.LayoutParams(dp(size), dp(size)));
        return image;
    }

    private void connectionScreen(String error) {
        root.removeAllViews();
        LinearLayout panel = column();
        panel.setPadding(0, dp(24), 0, dp(16));
        ScrollView scroll = new ScrollView(this);
        scroll.addView(panel);
        add(root, scroll, FULL, 0, 1, 0);
        panel.addView(logo(72));
        add(panel, text("Fyodor", 32, INK, true), 12);
        add(panel, text("Chat with models running on your computer.", 16, MUTED, false), 4);
        add(panel, text("Server address", 14, INK, true), 28);
        address = field("wss://host:8443/ws", InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI, 512);
        address.setText(endpoint == null ? prefs.getString("endpoint", "") : endpoint);
        add(panel, address, 8);
        add(panel, text("Access token", 14, INK, true), 18);
        secret = field("Paste the 64-character token", InputType.TYPE_CLASS_TEXT |
            InputType.TYPE_TEXT_VARIATION_PASSWORD | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS, 128);
        secret.setImeOptions(EditorInfo.IME_ACTION_DONE | EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        secret.setOnEditorActionListener((view, id, event) -> {
            if (id != EditorInfo.IME_ACTION_DONE) return false;
            connect.performClick(); return true;
        });
        add(panel, secret, 8);
        add(panel, text("Your token stays in memory only during sign-in.", 13, MUTED, false), 8);
        save = new CheckBox(this);
        save.setText("Save recent chats on this device");
        save.setChecked(prefs.getBoolean("save", false));
        save.setTextColor(INK);
        add(panel, save, 12);
        connect = action("Connect", true, this::connect);
        add(panel, connect, 16);
        status = text(error == null ? "" : error, 14, RED, false);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(panel, status, 12);
        add(panel, action("Get updates on GitHub", false, this::openReleases), 12);
    }

    private void connect() {
        if (!connect.isEnabled()) return;
        String token = secret.getText().toString().trim();
        try { endpoint = RemoteClient.endpoint(address.getText().toString()); }
        catch (IllegalArgumentException e) { address.setError("Use wss://host:8443/ws"); return; }
        if (!token.matches("[a-fA-F0-9]{64}")) {
            secret.setError("Enter a 64-character hexadecimal token."); return;
        }
        remember = save.isChecked();
        secret.setText("");
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(secret.getWindowToken(), 0);
        enable(connect, false); enable(address, false); enable(save, false); enable(secret, false);
        status.setTextColor(MUTED); status.setText("Connecting securely…");
        handler.postDelayed(timeout, 20000);
        try { remote.connect(endpoint, token); }
        catch (IllegalArgumentException e) { onDisconnect("Check the server address."); }
    }

    @Override public void onReady() {
        handler.removeCallbacks(timeout);
        prefs.edit().putString("endpoint", endpoint).putBoolean("save", remember).apply();
        conversations.clear();
        if (remember) {
            try {
                JSONArray history = new JSONArray(prefs.getString(endpoint, "[]"));
                for (int i = 0; i < history.length(); ++i) conversations.add(history.getJSONArray(i));
            } catch (JSONException invalid) { conversations.clear(); }
        }
        models.clear();
        chat = new JSONArray();
        model = listId = chatId = null;
        root.removeAllViews();
        LinearLayout header = row();
        header.addView(logo(42));
        LinearLayout title = column();
        add(title, text("Fyodor", 21, INK, true), 0);
        TextView host = text(endpoint.substring(6, endpoint.length() - 3), 13, GREEN, false);
        host.setSingleLine(); host.setEllipsize(TextUtils.TruncateAt.END);
        add(title, host, 0);
        add(header, title, 0, WRAP, 1, 10);
        menu = action("Menu", false, this::openMenu);
        add(header, menu, WRAP, WRAP, 0, 8);
        add(root, header, 0);
        LinearLayout bar = row();
        modelButton = action("Models", false, this::pickModel);
        modelButton.setSingleLine(); modelButton.setEllipsize(TextUtils.TruncateAt.END);
        add(bar, modelButton, 0, WRAP, 1, 0);
        add(bar, action("Chats", false, this::history), WRAP, WRAP, 0, 8);
        add(root, bar, 12);
        viewport = new ScrollView(this);
        transcript = column();
        transcript.setPadding(0, 0, 0, dp(16));
        viewport.addView(transcript);
        add(root, viewport, FULL, 0, 1, 4);
        status = text("", 13, MUTED, false);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(root, status, 4);
        LinearLayout entry = row();
        composer = field("Message Fyodor", InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES, 12000);
        composer.setSingleLine(false);
        composer.setMaxLines(4);
        composer.setImeOptions(EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        add(entry, composer, 0, WRAP, 1, 0);
        send = action("Send", true, this::submit);
        add(entry, send, WRAP, WRAP, 0, 8);
        add(root, entry, 8);
        render();
        refresh();
    }

    @Override public void onDisconnect(String reason) {
        handler.removeCallbacks(timeout);
        if (chatId != null) finishReply("Connection closed.");
        listId = null;
        connectionScreen(reason);
    }

    private void update(String message, boolean error) {
        status.setText(message);
        status.setTextColor(error ? RED : MUTED);
        status.setVisibility(message.isEmpty() ? View.GONE : View.VISIBLE);
        modelButton.setText(model == null ? "Refresh models" : "Model " + model + "  ▾");
        enable(modelButton, chatId == null && listId == null);
        send.setText(chatId == null ? "Send" : "Stop");
        send.setBackground(rounded(chatId == null ? BLUE : RED, 16, false));
        enable(send, model != null && listId == null && !stopping);
    }

    private void refresh() {
        if (chatId != null || listId != null) return;
        try {
            listId = remote.models();
            if (listId != null) update("Checking loaded models…", false);
        } catch (JSONException e) { update("Could not request the model list.", true); }
    }

    private void pickModel() {
        if (models.isEmpty()) { refresh(); return; }
        String[] labels = new String[models.size()];
        for (int i = 0; i < labels.length; ++i) labels[i] = "Model " + models.get(i);
        new AlertDialog.Builder(this).setTitle("Loaded models")
            .setSingleChoiceItems(labels, models.indexOf(model), (dialog, i) -> {
                model = models.get(i); dialog.dismiss(); update("", false);
            }).setNeutralButton("Refresh", (dialog, i) -> refresh()).show();
    }

    private void submit() {
        if (chatId != null) {
            stopping = true;
            update("Stopping…", false);
            remote.cancel(chatId);
            return;
        }
        String input = composer.getText().toString().trim();
        if (input.isEmpty() || model == null || listId != null) return;
        try {
            JSONObject user = new JSONObject().put("role", "user").put("content", input);
            JSONArray context = new JSONArray();
            for (int i = Math.max(0, chat.length() - 24); i < chat.length(); ++i) context.put(chat.get(i));
            context.put(user);
            chatId = remote.chat(model, context, limit);
            if (chatId == null) return;
            if (chat.length() == 0) transcript.removeAllViews();
            chat.put(user);
            composer.setText("");
            bubble(true, input);
            reply = bubble(false, "…");
            response.setLength(0);
            update("Waiting for model " + model + "…", false);
            scrollDown();
        } catch (JSONException e) { update("Could not send this message.", true); }
    }

    @Override public void onMessage(JSONObject event) {
        String id = event.optString("id"), type = event.optString("type");
        JSONObject data = event.optJSONObject("data");
        boolean error = "error".equals(type);
        if (id.equals(listId)) {
            listId = null;
            models.clear();
            JSONArray entries = data == null ? null : data.optJSONArray("data");
            for (int i = 0; entries != null && i < entries.length(); ++i) {
                JSONObject entry = entries.optJSONObject(i);
                if (entry == null || "embedding".equals(entry.optString("type"))) continue;
                String candidate = entry.optString("id", "");
                if (candidate.matches("[1-9][0-9]*")) models.add(candidate);
            }
            if (!models.contains(model)) model = models.isEmpty() ? null : models.get(0);
            update(error ? event.optString("message", "Unable to load models.") :
                model == null ? "Load a chat model on the server, then refresh." : "", error);
        } else if (id.equals(chatId)) {
            if (error) {
                finishReply(stopping || event.optInt("status") == 499 ? "Stopped." :
                    event.optString("message", "The request failed."));
                return;
            }
            JSONArray choices = data == null ? null : data.optJSONArray("choices");
            JSONObject choice = choices == null ? null : choices.optJSONObject(0);
            JSONObject delta = choice == null ? null : choice.optJSONObject("delta");
            if (delta == null && choice != null && response.length() == 0) delta = choice.optJSONObject("message");
            if (delta != null && delta.opt("content") instanceof String) {
                boolean follow = !viewport.canScrollVertically(1);
                String part = delta.optString("content");
                if (response.length() == 0) { reply.setText(""); update("", false); }
                response.append(part);
                reply.append(part);
                if (follow) scrollDown();
            }
            if ("done".equals(type)) finishReply(response.length() == 0 ? "No text returned." : "");
        }
    }

    private void finishReply(String notice) {
        chatId = null; stopping = false;
        if (response.length() == 0) {
            // Unanswered prompts stay editable and never enter the next turn twice.
            JSONObject user = chat.optJSONObject(chat.length() - 1);
            if (user != null && composer.length() == 0) composer.setText(user.optString("content"));
            chat.remove(chat.length() - 1);
            render();
        } else {
            try {
                chat.put(new JSONObject().put("role", "assistant").put("content", response.toString()));
            } catch (JSONException invalid) { throw new IllegalStateException(invalid); }
            conversations.remove(chat);
            conversations.addFirst(chat);
            while (conversations.size() > 12) conversations.removeLast();
            while (chat.length() > 48) { chat.remove(0); chat.remove(0); }
            if (remember) prefs.edit().putString(endpoint, new JSONArray(conversations).toString()).apply();
        }
        update(notice, !notice.isEmpty() && !"Stopped.".equals(notice));
    }

    private TextView bubble(boolean user, String message) {
        LinearLayout panel = column();
        panel.setBackground(rounded(user ? PALE : WHITE, 18, false));
        panel.setPadding(dp(16), dp(12), dp(16), dp(14));
        add(panel, text(user ? "You" : "Fyodor", 13, user ? BLUE : MUTED, true), 0);
        TextView body = text(message, 16, INK, false);
        body.setTextIsSelectable(true);
        add(panel, body, 5);
        add(transcript, panel, 12);
        return body;
    }

    private void render() {
        transcript.removeAllViews();
        if (chat.length() == 0) {
            add(transcript, text("Start a conversation", 23, INK, true), 32);
            add(transcript, text("Choose a model above and send a message, or open a recent chat.", 15, MUTED, false), 8);
        }
        for (int i = 0; i < chat.length(); ++i) {
            JSONObject message = chat.optJSONObject(i);
            if (message != null) bubble("user".equals(message.optString("role")), message.optString("content"));
        }
        scrollDown();
    }
    private void scrollDown() {
        ScrollView current = viewport;
        current.post(() -> current.scrollTo(0, current.getChildAt(0).getHeight()));
    }

    private void history() {
        if (chatId != null) { Toast.makeText(this, "Stop the reply before switching chats.", Toast.LENGTH_SHORT).show(); return; }
        String[] titles = new String[conversations.size() + 1];
        titles[0] = "＋  New chat";
        for (int i = 1; i < titles.length; ++i) {
            String first = conversations.get(i - 1).optJSONObject(0).optString("content").replace('\n', ' ');
            titles[i] = first.length() <= 60 ? first : first.substring(0, 59) + "…";
        }
        new AlertDialog.Builder(this).setTitle(remember ? "Recent chats" : "Chats this session")
            .setItems(titles, (dialog, i) -> {
                chat = i == 0 ? new JSONArray() : conversations.get(i - 1);
                render(); update("", false);
            }).show();
    }

    private void openReleases() {
        // This browser request has no access to the gateway token or chat state.
        Intent intent = new Intent(Intent.ACTION_VIEW, Uri.parse(RELEASES));
        intent.addCategory(Intent.CATEGORY_BROWSABLE);
        try {
            startActivity(intent);
        } catch (ActivityNotFoundException | SecurityException error) {
            new AlertDialog.Builder(this).setTitle("Open this address in a browser")
                .setMessage(RELEASES).setPositiveButton("OK", null).show();
        }
    }

    private String updateLabel() {
        try {
            String version = getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
            return "Get updates on GitHub · Installed " + version;
        } catch (PackageManager.NameNotFoundException ignored) {
            return "Get updates on GitHub";
        }
    }

    private void openMenu() {
        PopupMenu popup = new PopupMenu(this, menu);
        popup.getMenu().add("Refresh models").setEnabled(chatId == null && listId == null)
            .setOnMenuItemClickListener(item -> { refresh(); return true; });
        popup.getMenu().add("Reply length").setOnMenuItemClickListener(item -> {
            int[] limits = {128, 256, 512, 1024, 2048};
            String[] labels = new String[limits.length];
            int active = 0;
            for (int i = 0; i < limits.length; ++i) {
                labels[i] = limits[i] + " tokens";
                if (limits[i] == limit) active = i;
            }
            new AlertDialog.Builder(this).setTitle("Maximum reply length").setSingleChoiceItems(labels, active, (dialog, i) -> {
                limit = limits[i]; prefs.edit().putInt("limit", limit).apply(); dialog.dismiss();
            }).show();
            return true;
        });
        popup.getMenu().add("Clear recent chats").setEnabled(chatId == null).setOnMenuItemClickListener(item -> {
            new AlertDialog.Builder(this).setTitle("Clear chats for this server?")
                .setMessage("This removes all conversations saved for this address on this device.")
                .setNegativeButton("Cancel", null).setPositiveButton("Clear", (dialog, i) -> {
                    conversations.clear(); chat = new JSONArray(); prefs.edit().remove(endpoint).apply(); render();
                }).show();
            return true;
        });
        popup.getMenu().add(updateLabel()).setOnMenuItemClickListener(item -> {
            openReleases(); return true;
        });
        popup.getMenu().add("Disconnect").setOnMenuItemClickListener(item -> {
            remote.close(); onDisconnect(null); return true;
        });
        popup.show();
    }
}
