package ffm.llama.spring.toolcalls.parsers;

import com.fasterxml.jackson.databind.JsonNode;
import ffm.llama.spring.toolcalls.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static ffm.llama.spring.utils.JsonUtil.readObjects;

/**
 * Mistral v3/v7
 */
public class MistralParser implements ToolCallParser {

    private static final String TAG = "[TOOL_CALLS]";

    // functionName[ARGS]{...}, with an optional [CALL_ID]
    private static final Pattern NAMED_CALL =
            Pattern.compile("\\s*([\\w.-]+)\\s*(?:\\[CALL_ID][^\\[]*)?(?:\\[ARGS])?\\s*(?=\\{)");

    @Override
    public List<ToolCall> parseToolCalls(String output) {
        List<ToolCall> calls = new ArrayList<>();
        int start = output.indexOf(TAG);
        while (start != -1) {
            start += TAG.length();
            Matcher named = NAMED_CALL.matcher(output).region(start, output.length());
            if (named.lookingAt()) {
                List<JsonNode> arguments = readObjects(output, named.end());
                if (!arguments.isEmpty()) calls.add(new ToolCall(named.group(1), arguments.getFirst().toString()));
            } else {
                // [TOOL_CALLS][{"name": ..., "arguments": ...}]
                calls.addAll(ToolCallJson.readCalls(output, start));
            }
            start = output.indexOf(TAG, start);
        }
        return calls;
    }
}
