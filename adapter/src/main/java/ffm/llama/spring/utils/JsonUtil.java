package ffm.llama.spring.utils;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.ai.tool.ToolCallback;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class JsonUtil {
    public static final ObjectMapper objectMapper = new ObjectMapper();

    /**
     * Read consecutive JSON objects, ignoring any text after them.
     * Commas, semicolons and list brackets between them are skipped, also when a bracket is missing.
     *
     * @param start index of the first object, or of whitespace or a bracket before it
     */
    public static List<JsonNode> readObjects(String text, int start) {
        List<JsonNode> objects = new ArrayList<>();
        int position = start;
        while (true) {
            while (position < text.length() && " \t\r\n,;[]".indexOf(text.charAt(position)) >= 0) position++;
            if (position >= text.length() || text.charAt(position) != '{') return objects;

            try (JsonParser parser = objectMapper.getFactory().createParser(text.substring(position))) {
                parser.nextToken();
                objects.add(parser.readValueAsTree());
                position += (int) parser.currentLocation().getCharOffset();
            } catch (Exception exception) {
                String snippet = text.substring(position, Math.min(text.length(), position + 80)).replace('\n', ' ');
                System.err.println("Invalid tool call JSON: " + snippet);
                return objects;
            }
        }
    }

    public static String formatToolsAsJson(Map<String, ToolCallback> callbacks) {
        try {
            List<Map<String, Object>> tools = new ArrayList<>();
            for (ToolCallback cb : callbacks.values()) {
                // Llama writes invalid calls when "type" does not come first
                Map<String, Object> tool = new LinkedHashMap<>();
                tool.put("type", "function");
                Map<String, Object> function = new LinkedHashMap<>();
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
