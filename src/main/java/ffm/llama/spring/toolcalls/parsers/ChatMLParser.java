package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * ChatML (used by many models including Phi, Qwen, etc.)
 */
public class ChatMLParser implements ToolCallParser {

    // A Markdown code block, or a tag other than the one asked for: Qwen2.5-Coder writes <tools> or <response>
    private static final Pattern WRAPPED_JSON = Pattern.compile("(?:```(?:json)?|<\\w+>)\\s*(?=[{\\[])");

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = ToolCallJson.afterTags(output, "<tool_call>");
        if (!calls.isEmpty()) return calls;

        calls = new ArrayList<>();
        Matcher wrapped = WRAPPED_JSON.matcher(output);
        while (wrapped.find()) {
            calls.addAll(ToolCallJson.readUnmarkedCalls(output, wrapped.end()));
        }
        return calls.isEmpty() ? ToolCallJson.bare(output) : calls;
    }
}
