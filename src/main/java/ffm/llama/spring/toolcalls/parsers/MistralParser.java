package ffm.llama.spring.toolcalls.parsers;

import com.fasterxml.jackson.databind.JsonNode;
import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static ffm.llama.spring.utils.JsonUtil.objectMapper;

/**
 * Mistral v3/v7
 */
public class MistralParser implements ToolCallParser {

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>();

        // First try standard JSON array format: [TOOL_CALLS][{...}][/TOOL_CALLS]
        Pattern standardPattern = Pattern.compile("\\[TOOL_CALLS\\]\\s*\\[(.*?)\\]\\s*\\[/TOOL_CALLS\\]", Pattern.DOTALL);
        Matcher standardMatcher = standardPattern.matcher(output);
        if (standardMatcher.find()) {
            String inner = standardMatcher.group(1).trim();
            String arrayJson = "[" + inner + "]";
            try {
                JsonNode array = objectMapper.readTree(arrayJson);
                for (JsonNode node : array) {
                    calls.add(new ToolCall(node.get("name").asText(), node.get("arguments").toString()));
                }
                return calls;
            } catch (Exception exception) {
                // Not a valid JSON array, fall through to shorthand
            }
        }

        // Fallback: [TOOL_CALLS]functionName[ARGS]{...} optionally with [/TOOL_CALLS]
        Pattern fallbackPattern = Pattern.compile("\\[TOOL_CALLS\\]\\s*([a-zA-Z_][a-zA-Z0-9_]*)\\s*\\[ARGS\\]\\s*(\\{.*?\\})\\s*(?:\\[/TOOL_CALLS\\])?", Pattern.DOTALL);
        Matcher fallbackMatcher = fallbackPattern.matcher(output);
        while (fallbackMatcher.find()) {
            String name = fallbackMatcher.group(1).trim();
            String arguments = fallbackMatcher.group(2).trim();
            try {
                objectMapper.readTree(arguments);
                calls.add(new ToolCall(name, arguments));
            } catch (Exception exception) {
                System.err.println("Invalid JSON in fallback tool call for " + name + ": " + exception.getMessage());
            }
        }
        return calls;
    }
}
