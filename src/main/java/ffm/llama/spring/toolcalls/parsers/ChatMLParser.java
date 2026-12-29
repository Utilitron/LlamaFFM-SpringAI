package ffm.llama.spring.toolcalls.parsers;

import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static ffm.llama.spring.utils.JsonUtil.readJson;

/**
 * ChatML (used by many models including Phi, Qwen, etc.)
 */
public class ChatMLParser implements ToolCallParser {

    private static final Pattern CODE_BLOCK = Pattern.compile("```json\\s*(?=[{\\[])");

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>(ToolCallJson.betweenTags(output, "<tool_call>", "</tool_call>"));
        if (!calls.isEmpty()) return calls;

        // Then try Markdown JSON code blocks
        Matcher codeBlock = CODE_BLOCK.matcher(output);
        while (codeBlock.find()) {
            calls.addAll(ToolCallJson.toCalls(readJson(output, codeBlock.end())));
        }
        return calls.isEmpty() ? ToolCallJson.bare(output) : calls;
    }
}
