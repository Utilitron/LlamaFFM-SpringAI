package ffm.llama.spring;

import ffm.llama.binding.LlamaLoader;
import ffm.llama.message.LlmMessage;
import ffm.llama.message.LlmMessageWithTools;
import ffm.llama.message.MessageRole;
import ffm.llama.service.LlmService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.function.FunctionToolCallback;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.*;

/**
 * Tests the adapter with a scripted LlmService, so no model is needed.
 * LlmService loads the native library when its class initializes, so these are skipped without it.
 */
@EnabledIf("nativeLibraryAvailable")
class LlamaFFMChatModelTest {

    record City(String city) {}

    private static final String TOOL_CALLS = """
            <tool_call>{"name": "weather", "arguments": {"city": "Oslo"}}</tool_call>
            <tool_call>{"name": "weather", "arguments": {"city": "Rome"}}</tool_call>""";

    static boolean nativeLibraryAvailable() {
        try {
            LlamaLoader.load();
            return true;
        } catch (UnsatisfiedLinkError | IllegalStateException e) {
            return false;
        }
    }

    private final Deque<List<String>> replies = new ArrayDeque<>();
    private final List<List<LlmMessage>> conversations = new ArrayList<>();
    private final List<String> toolInputs = new ArrayList<>();
    private int tokensGenerated;
    private LlamaFFMChatModel model;
    private ToolCallback weather;

    @BeforeEach
    void setUp() {
        LlmService service = mock(LlmService.class);
        LlmService.ModelInfo info = mock(LlmService.ModelInfo.class);
        when(info.templateName()).thenReturn("chatml");
        when(service.getModelInfo(anyString())).thenReturn(info);
        doAnswer(invocation -> {
            conversations.add(List.copyOf(invocation.<List<LlmMessage>>getArgument(1)));
            Consumer<String> callback = invocation.getArgument(3);
            try {
                for (String token : replies.remove()) {
                    tokensGenerated++;
                    callback.accept(token);
                }
            } catch (RuntimeException e) {
                // LlmService wraps whatever the callback throws
                throw new RuntimeException("Generation failed", new RuntimeException("Generation failed", e));
            }
            return null;
        }).when(service).generateStreaming(anyString(), any(), any(), any());

        model = new LlamaFFMChatModel(service, "/models/test.gguf",
                LlamaFFMChatOptions.builder().minP(0.1f).seed(7).build());
        weather = FunctionToolCallback.builder("weather", (City input) -> {
                    toolInputs.add(input.city());
                    return "sunny in " + input.city();
                })
                .description("Get the weather")
                .inputType(City.class)
                .build();
    }

    @Test
    @DisplayName("ChatClient should run tool calls and return the final answer")
    void shouldRunToolCalls() {
        replies.add(List.of(TOOL_CALLS));
        replies.add(List.of("Both ", "sunny"));

        String answer = ChatClient.create(model).prompt().user("Weather?").toolCallbacks(weather).call().content();

        assertEquals("Both sunny", answer);
        assertToolRound();
    }

    @Test
    @DisplayName("Tool requests should respect maxTokens and stop sequences")
    void shouldLimitToolRequests() {
        replies.add(List.of("a", "b", "c"));
        replies.add(List.of("a", "b", "c"));
        List<ToolCallback> tools = List.of(weather);

        assertEquals("ab", model.call(new Prompt("hi", LlamaFFMChatOptions.builder()
                .toolCallbacks(tools).maxTokens(2).build())).getResult().getOutput().getText());
        assertEquals("a", model.call(new Prompt("hi", LlamaFFMChatOptions.builder()
                .toolCallbacks(tools).stopSequences(List.of("b")).build())).getResult().getOutput().getText());
        assertEquals(4, tokensGenerated);
    }

    private void assertToolRound() {
        assertEquals(List.of("Oslo", "Rome"), toolInputs);
        assertInstanceOf(LlmMessageWithTools.class, conversations.getFirst().getFirst());

        List<LlmMessage> second = conversations.get(1);
        assertTrue(second.stream().anyMatch(m -> m.role() == MessageRole.ASSISTANT && m.content().contains("<tool_call>")),
                "The model should see its own tool call");
        assertEquals(2, second.stream().filter(m -> m.role() == MessageRole.TOOL).count(),
                "The model should see every tool result");
    }

    @Test
    @DisplayName("Should stop at maxTokens")
    void shouldStopAtMaxTokens() {
        replies.add(List.of("a", "b", "c", "d"));
        replies.add(List.of("a", "b", "c", "d"));
        Prompt prompt = new Prompt("hi", LlamaFFMChatOptions.builder().maxTokens(2).build());

        assertEquals("ab", model.call(prompt).getResult().getOutput().getText());
        assertEquals(2, model.stream(prompt).collectList().block().size());
        assertEquals(4, tokensGenerated);
    }

    @Test
    @DisplayName("Should stop at a stop sequence and remove it")
    void shouldStopAtStopSequence() {
        replies.add(List.of("a", "EN", "D", "x"));
        Prompt prompt = new Prompt("hi", LlamaFFMChatOptions.builder().stopSequences(List.of("END")).build());

        assertEquals("a", model.call(prompt).getResult().getOutput().getText());
        assertEquals(3, tokensGenerated);
    }

    @Test
    @DisplayName("Should remove Command-R's response markers")
    void shouldRemoveResponseMarkers() {
        replies.add(List.of("<|START_RESPONSE|>", "hi", "<|END_RESPONSE|>"));
        assertEquals("hi", model.call(new Prompt("hi")).getResult().getOutput().getText());
    }

    @Test
    @DisplayName("Should pass on errors that are not a stop")
    void shouldPropagateErrors() {
        assertThrows(RuntimeException.class, () -> model.call(new Prompt("hi")));
    }
}
