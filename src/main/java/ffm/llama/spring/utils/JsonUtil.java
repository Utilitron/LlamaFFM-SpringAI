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
     * Read the JSON object or array that starts at the given position, ignoring any text after it
     *
     * @param start index of the value, or of whitespace before it
     * @return the value, or null if there is no complete object or array there
     */
    public static JsonNode readJson(String text, int start) {
        try (JsonParser parser = objectMapper.getFactory().createParser(text.substring(start))) {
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
