package ffm.llama.spring.toolcalls.parsers;

import com.fasterxml.jackson.databind.JsonNode;
import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static ffm.llama.spring.utils.JsonUtil.objectMapper;

/**
 * Command-R (Cohere)
 */
public class CommandRParser implements ToolCallParser {

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>();

        // Look for <|START_ACTION|> ... <|END_ACTION|> block
        Pattern actionPattern = Pattern.compile("<\\|START_ACTION\\|>\\s*(\\[.*?\\])\\s*<\\|END_ACTION\\|>", Pattern.DOTALL);
        Matcher matcher = actionPattern.matcher(output);
        if (matcher.find()) {
            String arrayJson = matcher.group(1).trim();
            try {
                JsonNode array = objectMapper.readTree(arrayJson);
                for (JsonNode node : array) {
                    String name = node.get("tool_name").asText();
                    String arguments = node.get("parameters").toString();
                    calls.add(new ToolCall(name, arguments));
                }
            } catch (Exception e) {
                System.err.println("Failed to parse Command-R tool calls: " + e.getMessage());
            }
        }
        return calls;
    }
}