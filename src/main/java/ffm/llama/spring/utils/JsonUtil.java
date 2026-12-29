package ffm.llama.spring.utils;

import tools.jackson.core.JsonParser;
import tools.jackson.core.JsonToken;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import org.springframework.ai.tool.ToolCallback;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class JsonUtil {
    public static final JsonMapper objectMapper = JsonMapper.shared();

    /**
     * Read the JSON object or array that starts at the given position, ignoring any text after it
     *
     * @param start index of the value, or of whitespace before it
     * @return the value, or null if there is no complete object or array there
     */
    public static JsonNode readJson(String text, int start) {
        try (JsonParser parser = objectMapper.createParser(text.substring(start))) {
            JsonToken token = parser.nextToken();
            if (token == JsonToken.START_OBJECT || token == JsonToken.START_ARRAY) {
                return parser.readValueAsTree();
            }
        } catch (Exception exception) {
            String snippet = text.substring(start, Math.min(text.length(), start + 80)).replace('\n', ' ');
            System.err.println("Invalid tool call JSON: " + snippet);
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
