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
 * ChatML (used by many models including Phi, Qwen, etc.)
 */
public class ChatMLParser implements ToolCallParser {

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>();

        // First try <tool_call> tags
        Pattern tagPattern = Pattern.compile("<tool_call>");
        Matcher matcher = tagPattern.matcher(output);
        int lastIdx = 0;
        while (matcher.find(lastIdx)) {
            int tagEnd = matcher.end();
            int closingTag = output.indexOf("</tool_call>", tagEnd);
            if (closingTag == -1) { lastIdx = tagEnd; continue; }
            int jsonStart = output.indexOf('{', tagEnd);
            if (jsonStart == -1 || jsonStart > closingTag) { lastIdx = tagEnd; continue; }
            String json = extractNextJsonObject(output, jsonStart);
            if (json == null || jsonStart + json.length() > closingTag) { lastIdx = tagEnd; continue; }
            try {
                JsonNode node = objectMapper.readTree(json);
                calls.add(new ToolCall(node.get("name").asText(), node.get("arguments").toString()));
            } catch (Exception exception) {
                System.err.println("Invalid ChatML tool call JSON: " + exception.getMessage());
            }
            lastIdx = closingTag + 12;
        }
        if (!calls.isEmpty()) return calls;

        // Then try Markdown JSON code blocks: json ...
        Pattern codeBlockPattern = Pattern.compile("json\\s*(\\{.*?\\})\\s*", Pattern.DOTALL);
        Matcher codeMatcher = codeBlockPattern.matcher(output);
        while (codeMatcher.find()) {
            String json = codeMatcher.group(1).trim();
            try {
                JsonNode node = objectMapper.readTree(json);
                calls.add(new ToolCall(node.get("name").asText(), node.get("arguments").toString()));
            } catch (Exception exception) {
                System.err.println("Invalid JSON code block tool call: " + exception.getMessage());
            }
        }
        return calls;
    }
}
