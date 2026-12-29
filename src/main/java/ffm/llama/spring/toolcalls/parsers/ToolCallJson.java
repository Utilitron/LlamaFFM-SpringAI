package ffm.llama.spring.toolcalls.parsers;

import com.fasterxml.jackson.databind.JsonNode;
import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;

import static ffm.llama.spring.utils.JsonUtil.readJson;

/**
 * Reads tool calls written as JSON objects with a name and arguments
 */
final class ToolCallJson {

    private ToolCallJson() {}

    /**
     * Read the calls in a JSON object or array. Llama models write "parameters" for the arguments.
     */
    static List<ToolCall> toCalls(JsonNode node) {
        List<ToolCall> calls = new ArrayList<>();
        if (node == null) return calls;
        if (node.isArray()) {
            for (JsonNode element : node) calls.addAll(toCalls(element));
            return calls;
        }
        JsonNode name = node.get("name");
        if (name != null && name.isTextual()) {
            calls.add(new ToolCall(name.asText(), argumentsOf(node)));
        }
        return calls;
    }

    private static String argumentsOf(JsonNode call) {
        JsonNode arguments = call.has("arguments") ? call.get("arguments") : call.get("parameters");
        if (arguments == null || arguments.isNull()) return "{}";
        // Some models write the arguments as a string that contains JSON
        return arguments.isTextual() ? arguments.asText() : arguments.toString();
    }

    /**
     * Read a call from every pair of tags. The last closing tag may be missing.
     */
    static List<ToolCall> betweenTags(String output, String open, String close) {
        List<ToolCall> calls = new ArrayList<>();
        int start = output.indexOf(open);
        while (start != -1) {
            start += open.length();
            int end = output.indexOf(close, start);
            if (end == -1) end = output.length();
            int json = output.indexOf('{', start);
            if (json != -1 && json < end) calls.addAll(toCalls(readJson(output, json)));
            start = output.indexOf(open, start);
        }
        return calls;
    }

    /**
     * Read calls from output that is nothing but JSON
     */
    static List<ToolCall> bare(String output) {
        String text = output.replace("<|python_tag|>", "").strip();
        boolean isJson = text.startsWith("{") && text.endsWith("}") || text.startsWith("[") && text.endsWith("]");
        if (!isJson) return List.of();
        JsonNode node = readJson(text, 0);
        JsonNode first = node != null && node.isArray() ? node.get(0) : node;
        // Without arguments this is more likely an answer in JSON than a call
        boolean isCall = first != null && (first.has("arguments") || first.has("parameters"));
        return isCall ? toCalls(node) : List.of();
    }
}
