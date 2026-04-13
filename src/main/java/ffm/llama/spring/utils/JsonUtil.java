package ffm.llama.spring.utils;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.ai.tool.ToolCallback;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class JsonUtil {
    public static final ObjectMapper objectMapper = new ObjectMapper();

    /**
     * Extract the next complete JSON object from text starting at the given position.
     * Uses Jackson's streaming parser to correctly handle nested braces and strings.
     *
     * @param text the full model output
     * @param startPosition the index to start scanning (must be at or before the opening '{')
     * @return the JSON object as a compact string, or null if no valid JSON object found
     */
    public static String extractNextJsonObject(String text, int startPosition) {
        try (JsonParser parser = objectMapper.getFactory().createParser(text.substring(startPosition))) {
            while (!parser.isClosed()) {
                JsonToken token = parser.nextToken();
                if (token == JsonToken.START_OBJECT) {
                    JsonNode node = parser.readValueAsTree();
                    return node.toString();
                }
            }
        } catch (Exception exception) {
            // Show a snippet of the text around the failure position
            int snippetStart = Math.max(0, startPosition - 20);
            int snippetEnd = Math.min(text.length(), startPosition + 80);
            String snippet = text.substring(snippetStart, snippetEnd).replace('\n', ' ');
            System.err.println("Failed to extract JSON object from position " + startPosition +
                    " (snippet: ..." + snippet + "...): " + exception.getMessage());
        }
        return null;
    }

    public static String formatToolsAsJson(Map<String, ToolCallback> callbacks) {
        try {
            List<Map<String, Object>> tools = new ArrayList<>();
            for (ToolCallback cb : callbacks.values()) {
                Map<String, Object> tool = new HashMap<>();
                tool.put("type", "function");
                Map<String, Object> function = new HashMap<>();
                function.put("name", cb.getToolDefinition().name());
                function.put("description", cb.getToolDefinition().description());
                // Parse the schema string into a JsonNode
                String schemaString = cb.getToolDefinition().inputSchema();
                JsonNode schemaNode = objectMapper.readTree(schemaString);
                function.put("parameters", schemaNode);
                tool.put("function", function);
                tools.add(tool);
            }
            return objectMapper.writeValueAsString(tools);
        } catch (Exception e) {
            return "[]";
        }
    }
}
