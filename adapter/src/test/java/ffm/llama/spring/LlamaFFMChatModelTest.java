package ffm.llama.spring;

import ffm.llama.binding.LlamaLoader;
import ffm.llama.chat.ChatRequest;
import ffm.llama.chat.Message;
import ffm.llama.chat.ToolCall;
import ffm.llama.message.LlmMessage;
import ffm.llama.message.LlmMessageWithTools;
import ffm.llama.message.MessageRole;
import ffm.llama.service.LlmService;
import ffm.llama.session.GenerationResult;
import ffm.llama.session.GenerationResult.FinishReason;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.function.FunctionToolCallback;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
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
    private final Deque<Message> answers = new ArrayDeque<>();
    private final List<ChatRequest> requests = new ArrayList<>();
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
            int maxTokens = invocation.getArgument(3);
            Predicate<String> callback = invocation.getArgument(4);
            int generated = 0;
            FinishReason reason = FinishReason.END_OF_GENERATION;
            for (String token : replies.remove()) {
                tokensGenerated++;
                generated++;
                if (!callback.test(token)) {
                    reason = FinishReason.CALLBACK;
                    break;
                }
                if (generated == maxTokens) {
                    reason = FinishReason.MAX_TOKENS;
                    break;
                }
            }
            return new GenerationResult(10, generated, reason);
        }).when(service).generateStreaming(anyString(), any(), any(), anyInt(), any());

        when(service.chat(anyString(), any(), any(), anyInt(), any())).thenAnswer(invocation -> {
            requests.add(invocation.getArgument(1));
            int maxTokens = invocation.getArgument(3);
            Predicate<LlmService.ChatDelta> callback = invocation.getArgument(4);
            Message answer = answers.remove();
            FinishReason reason = maxTokens == 1 ? FinishReason.MAX_TOKENS : FinishReason.END_OF_GENERATION;
            if (!answer.reasoningContent().isEmpty()) callback.test(new LlmService.ChatDelta("", answer.reasoningContent()));
            for (String word : answer.content().split("(?<= )")) {
                if (!word.isEmpty() && !callback.test(new LlmService.ChatDelta(word, ""))) {
                    reason = FinishReason.CALLBACK;
                    break;
                }
            }
            return new LlmService.ChatResult(answer, "", new GenerationResult(10, 5, reason));
        });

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

    @Test
    @DisplayName("Should run tool calls while streaming, and stream only the text")
    void shouldRunToolCallsWhenStreaming() {
        replies.add(List.of("Let me ", "check. ", TOOL_CALLS));
        replies.add(List.of("Both ", "sunny"));

        List<ChatResponse> chunks = model.stream(new Prompt("Weather?", LlamaFFMChatOptions.builder()
                .toolCallbacks(List.of(weather)).build())).collectList().block();

        assertEquals(List.of("Let me ", "check. ", "Both ", "sunny", ""), texts(chunks));
        assertToolRound();
        // The usage covers both replies
        assertReported("STOP", 20, 5, chunks.getLast());
    }

    @Test
    @DisplayName("Streaming with tools should deliver an answer that only looks like a tool call")
    void shouldStreamAnswerThatLooksLikeCall() {
        replies.add(List.of("Use ", "a[", "0", "]"));

        List<ChatResponse> chunks = model.stream(new Prompt("How?", LlamaFFMChatOptions.builder()
                .toolCallbacks(List.of(weather)).build())).collectList().block();

        assertEquals(List.of("Use ", "a", "[0]"), texts(chunks));
        assertEquals(List.of(), toolInputs);
    }

    @Test
    @DisplayName("A cancelled stream should not run tools")
    void shouldNotRunToolsAfterCancellation() {
        replies.add(List.of("Let me check. ", TOOL_CALLS));

        model.stream(new Prompt("Weather?", LlamaFFMChatOptions.builder().toolCallbacks(List.of(weather)).build())).blockFirst();

        assertEquals(List.of(), toolInputs);
        assertEquals(1, conversations.size());
    }

    @Test
    @DisplayName("Should return tool calls when the application runs them itself")
    void shouldReturnToolCalls() {
        replies.add(List.of("Hm. ", TOOL_CALLS));
        replies.add(List.of("Hm. ", TOOL_CALLS));
        Prompt prompt = new Prompt("Weather?", LlamaFFMChatOptions.builder()
                .toolCallbacks(List.of(weather)).internalToolExecutionEnabled(false).build());

        for (ChatResponse response : List.of(model.call(prompt), model.stream(prompt).blockLast())) {
            assertEquals(List.of("weather", "weather"), response.getResult().getOutput().getToolCalls().stream()
                    .map(AssistantMessage.ToolCall::name).toList());
            assertReported("TOOL_CALLS", 10, 2, response);
        }
        assertEquals(List.of(), toolInputs);
    }

    private static List<String> texts(List<ChatResponse> chunks) {
        return chunks.stream().map(chunk -> chunk.getResult().getOutput().getText()).toList();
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
        List<ChatResponse> chunks = model.stream(prompt).collectList().block();
        assertEquals(List.of("a", "b", ""), texts(chunks));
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
    @DisplayName("Should report why the reply ended, and its tokens")
    void shouldReportFinishReasonAndUsage() {
        LlamaFFMChatOptions options = LlamaFFMChatOptions.builder().maxTokens(2).stopSequences(List.of("END")).build();
        for (var expected : Map.of(List.of("a"), "STOP", List.of("a", "b", "c"), "LENGTH", List.of("a", "END"), "STOP").entrySet()) {
            replies.add(expected.getKey());
            replies.add(expected.getKey());
            int tokens = Math.min(2, expected.getKey().size());
            Prompt prompt = new Prompt("hi", options);
            assertReported(expected.getValue(), 10, tokens, model.call(prompt));
            assertReported(expected.getValue(), 10, tokens, model.stream(prompt).blockLast());
        }
    }

    private static void assertReported(String finishReason, int promptTokens, int completionTokens, ChatResponse response) {
        assertEquals(finishReason, response.getResult().getMetadata().getFinishReason());
        assertEquals("test.gguf", response.getMetadata().getModel());
        assertEquals(promptTokens, response.getMetadata().getUsage().getPromptTokens());
        assertEquals(completionTokens, response.getMetadata().getUsage().getCompletionTokens());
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

    private static Prompt thinking(LlamaFFMChatOptions.Builder options) {
        return new Prompt("hi", options.thinking(true).build());
    }

    private static Object thoughts(ChatResponse response) {
        return response.getResult().getOutput().getMetadata().get("reasoningContent");
    }

    @Test
    @DisplayName("Should turn thinking on or off and keep the thoughts apart from the answer")
    void shouldSeparateThoughts() {
        answers.add(Message.assistant("It is 4", "2 + 2"));
        answers.add(Message.assistant("It is 4", "2 + 2"));
        answers.add(Message.assistant("4"));

        ChatResponse response = model.call(thinking(LlamaFFMChatOptions.builder()));
        assertEquals("It is 4", response.getResult().getOutput().getText());
        assertEquals("2 + 2", thoughts(response));
        assertReported("STOP", 10, 5, response);

        List<ChatResponse> chunks = model.stream(thinking(LlamaFFMChatOptions.builder())).collectList().block();
        assertEquals(List.of("", "It ", "is ", "4", ""), texts(chunks));
        assertEquals("2 + 2", thoughts(chunks.getFirst()));
        assertEquals("2 + 2", thoughts(chunks.getLast()));
        assertReported("STOP", 10, 5, chunks.getLast());

        assertNull(thoughts(model.call(new Prompt("hi", LlamaFFMChatOptions.builder().thinking(false).build()))));
        assertEquals(List.of(true, true, false), requests.stream().map(ChatRequest::isEnableThinking).toList());
    }

    @Test
    @DisplayName("Should apply stop sequences and the token limit with thinking set")
    void shouldStopWithThinking() {
        answers.add(Message.assistant("one END two"));
        assertEquals("one ", model.call(thinking(LlamaFFMChatOptions.builder().stopSequences(List.of("END")))).getResult().getOutput().getText());
        answers.add(Message.assistant("one"));
        assertReported("LENGTH", 10, 5, model.call(thinking(LlamaFFMChatOptions.builder().maxTokens(1))));
    }

    @Test
    @DisplayName("ChatClient should run tool calls with thinking set, and show the model its calls and thoughts")
    void shouldRunToolCallsWithThinking() {
        for (boolean streaming : List.of(false, true)) {
            requests.clear();
            toolInputs.clear();
            answers.add(new Message("assistant", "", null, "Look it up",
                    List.of(new ToolCall("id1", "weather", "{\"city\": \"Oslo\"}"), new ToolCall("id2", "weather", "{\"city\": \"Rome\"}")), null, null));
            answers.add(Message.assistant("Both sunny"));

            ChatClient.ChatClientRequestSpec request = ChatClient.create(model).prompt().user("Weather?").toolCallbacks(weather)
                    .options(LlamaFFMChatOptions.builder().thinking(true).build());
            assertEquals("Both sunny", streaming
                    ? String.join("", request.stream().content().collectList().block())
                    : request.call().content());

            assertEquals(List.of("Oslo", "Rome"), toolInputs);
            assertEquals("weather", requests.getFirst().getTools().getFirst().name());
            List<Message> second = requests.getLast().getMessages();
            assertEquals(List.of("user", "assistant", "tool", "tool"), second.stream().map(Message::role).toList());
            assertEquals("Look it up", second.get(1).reasoningContent());
            assertEquals(List.of("id1", "id2"), second.get(1).toolCalls().stream().map(ToolCall::id).toList());
            assertEquals(List.of("id1", "id2"), second.subList(2, 4).stream().map(Message::toolCallId).toList());
            assertTrue(second.getLast().content().contains("sunny in Rome"));
        }
    }
}
