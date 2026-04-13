package ffm.llama.spring.toolcalls.parsers;

import com.fasterxml.jackson.databind.JsonNode;
import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static ffm.llama.spring.utils.JsonUtil.extractNextJsonObject;
import static ffm.llama.spring.utils.JsonUtil.objectMapper;

/**
 * Generic fallback parser
 */
public class GenericParser implements ToolCallParser {

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>();
        Pattern tagPattern = Pattern.compile("<function_call>");
        Matcher matcher = tagPattern.matcher(output);
        int lastIdx = 0;
        while (matcher.find(lastIdx)) {
            int tagEnd = matcher.end();
            int closingTag = output.indexOf("</function_call>", tagEnd);
            if (closingTag == -1) {
                lastIdx = tagEnd;
                continue;
            }
            int jsonStart = output.indexOf('{', tagEnd);
            if (jsonStart == -1 || jsonStart > closingTag) {
                lastIdx = closingTag + 16;
                continue;
            }
            String json = extractNextJsonObject(output, jsonStart);
            if (json == null || jsonStart + json.length() > closingTag) {
                lastIdx = closingTag + 16;
                continue;
            }
            try {
                JsonNode node = objectMapper.readTree(json);
                calls.add(new ToolCall(node.get("name").asText(), node.get("arguments").toString()));
            } catch (Exception exception) {
                System.out.println("Invalid generic tool call JSON: " + exception.getMessage());
            }
            lastIdx = closingTag + 16;
        }
        return calls;
    }
}
