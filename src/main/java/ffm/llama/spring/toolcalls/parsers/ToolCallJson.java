package ffm.llama.spring.toolcalls.parsers;

import com.fasterxml.jackson.databind.JsonNode;
import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static ffm.llama.spring.utils.JsonUtil.readObjects;

/**
 * Reads tool calls written as JSON objects with a name and arguments
 */
final class ToolCallJson {

    // Gemma puts calls in a Markdown code block (json or tool_code), and Qwen2.5-Coder writes <tools> or <response>
    private static final Pattern WRAPPED_JSON = Pattern.compile("(?:```\\w*|<\\w+>)\\s*(?=[{\\[])");

    private ToolCallJson() {}

    /**
     * Read the calls that start at the given position, one or several, in a list or not
     */
    static List<ToolCall> readCalls(String output, int start) {
        return readCalls(output, start, null);
    }

    /**
     * Like {@link #readCalls}, for JSON without a marker that says it is a call.
     * Unless it names an offered tool, it is an answer in JSON.
     */
    static List<ToolCall> readUnmarkedCalls(String output, int start, Set<String> toolNames) {
        return readCalls(output, start, toolNames);
    }

    private static List<ToolCall> readCalls(String output, int start, Set<String> allowedNames) {
        List<ToolCall> calls = new ArrayList<>();
        for (JsonNode node : readObjects(output, start)) {
            // Command-R writes "tool_name"
            JsonNode name = node.has("name") ? node.get("name") : node.get("tool_name");
            // Llama 3.2 sometimes writes "function"
            if (name == null) name = node.get("function");
            // Llama and Command-R models write "parameters"
            JsonNode arguments = node.has("arguments") ? node.get("arguments") : node.get("parameters");
            if (name == null || !name.isTextual() || (allowedNames != null && !allowedNames.contains(name.asText()))) continue;
            calls.add(new ToolCall(name.asText(), toJson(arguments)));
        }
        return calls;
    }

    private static String toJson(JsonNode arguments) {
        if (arguments == null || arguments.isNull()) return "{}";
        // Some models write the arguments as a string that contains JSON
        return arguments.isTextual() ? arguments.asText() : arguments.toString();
    }

    /**
     * Read the calls after every opening tag. The closing tag may be missing.
     */
    static List<ToolCall> afterTags(String output, String open) {
        List<ToolCall> calls = new ArrayList<>();
        for (int tag = output.indexOf(open); tag != -1; tag = output.indexOf(open, tag + 1)) {
            calls.addAll(readCalls(output, tag + open.length()));
        }
        return calls;
    }

    /**
     * Read calls without a marker: output that is nothing but JSON, or JSON in a code block or other tag
     */
    static List<ToolCall> unmarked(String output, Set<String> toolNames) {
        List<ToolCall> calls = new ArrayList<>();
        Matcher wrapped = WRAPPED_JSON.matcher(output);
        while (wrapped.find()) {
            calls.addAll(readUnmarkedCalls(output, wrapped.end(), toolNames));
        }
        if (!calls.isEmpty()) return calls;

        String text = output.replace("<|python_tag|>", "").strip();
        boolean isJson = text.startsWith("{") && text.endsWith("}") || text.startsWith("[") && text.endsWith("]");
        return isJson ? readUnmarkedCalls(text, 0, toolNames) : List.of();
    }
}
