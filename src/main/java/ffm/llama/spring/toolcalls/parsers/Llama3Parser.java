package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static ffm.llama.spring.utils.JsonUtil.extractNextJsonObject;
import static ffm.llama.spring.utils.JsonUtil.objectMapper;

/**
 * Llama 3.1+
 */
public class Llama3Parser implements ToolCallParser {

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>();
        Pattern tagPattern = Pattern.compile("<function=([^>]+)>");
        Matcher matcher = tagPattern.matcher(output);
        int lastIdx = 0;
        while (matcher.find(lastIdx)) {
            String name = matcher.group(1).trim();
            int tagEnd = matcher.end();
            // find the first '{' after the tag (skip whitespace)
            int jsonStart = output.indexOf('{', tagEnd);
            if (jsonStart == -1) { lastIdx = tagEnd; continue; }
            // find the closing </function> for this tag
            int closingTag = output.indexOf("</function>", tagEnd);
            if (closingTag == -1) { lastIdx = tagEnd; continue; }
            // if another opening tag appears before the closing tag, this tag is malformed (skip it)
            int nextOpening = output.indexOf("<function=", tagEnd);
            if (nextOpening != -1 && nextOpening < closingTag) { lastIdx = tagEnd; continue; }
            // ensure the JSON is before the closing tag
            if (jsonStart > closingTag) { lastIdx = tagEnd; continue; }
            String json = extractNextJsonObject(output, jsonStart);
            if (json == null) { lastIdx = tagEnd; continue; }
            // find the closing </function> after the JSON
            closingTag = output.indexOf("</function>", jsonStart + json.length());
            if (closingTag == -1) { lastIdx = tagEnd; continue; }
            try {
                // validate JSON structure (optional, already valid from extractor)
                objectMapper.readTree(json);
                calls.add(new ToolCall(name, json));
            } catch (Exception exception) {
                System.err.println("Invalid JSON for function " + name + ": " + exception.getMessage());
            }
            lastIdx = closingTag + 11;
        }
        return calls;
    }
}