package ffm.llama.spring.autoconfigure;

import ffm.llama.binding.LlamaLoader;
import ffm.llama.config.ModelConfig;
import ffm.llama.service.LlmService;
import ffm.llama.spring.LlamaFFMChatModel;
import ffm.llama.spring.LlamaFFMChatOptions;
import ffm.llama.spring.LlamaFFMEmbeddingModel;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;
import org.mockito.ArgumentCaptor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.model.chat.client.autoconfigure.ChatClientAutoConfiguration;
import org.springframework.ai.model.tool.DefaultToolCallingManager;
import org.springframework.ai.model.tool.autoconfigure.ToolCallingAutoConfiguration;
import org.springframework.ai.model.tool.autoconfigure.ToolCallingProperties;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.ApplicationContext;
import org.springframework.core.env.SystemEnvironmentPropertySource;

import java.util.List;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class LlamaFFMAutoConfigurationTest {

    private static final String CHAT_PATH = "spring.ai.llamaffm.chat.model-path=/models/chat.gguf";
    private static final String EMBEDDING_PATH = "spring.ai.llamaffm.embedding.model-path=/models/embedding.gguf";

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(LlamaFFMAutoConfiguration.class));

    static boolean nativeLibraryAvailable() {
        try {
            LlamaLoader.load();
            return true;
        } catch (UnsatisfiedLinkError | IllegalStateException e) {
            return false;
        }
    }

    @Test
    @DisplayName("Should set up nothing without a model path")
    void shouldNeedModelPath() {
        runner.run(context -> assertThat(context).hasNotFailed()
                .doesNotHaveBean(LlmService.class)
                .doesNotHaveBean(LlamaFFMChatModel.class)
                .doesNotHaveBean(LlamaFFMEmbeddingModel.class));
    }

    @Test
    @DisplayName("Should set up nothing when another provider is selected")
    void shouldRespectSelectedProvider() {
        runner.withPropertyValues(CHAT_PATH, EMBEDDING_PATH,
                        "spring.ai.model.chat=ollama", "spring.ai.model.embedding=ollama")
                .run(context -> assertThat(context).hasNotFailed()
                        .doesNotHaveBean(LlmService.class)
                        .doesNotHaveBean(LlamaFFMChatModel.class)
                        .doesNotHaveBean(LlamaFFMEmbeddingModel.class));
    }

    /** Mocking LlmService loads the native library. */
    @EnabledIf("ffm.llama.spring.autoconfigure.LlamaFFMAutoConfigurationTest#nativeLibraryAvailable")
    @Nested
    class WithService {

        private final LlmService service = mock(LlmService.class);
        private final ArgumentCaptor<ModelConfig> config = ArgumentCaptor.forClass(ModelConfig.class);
        private final ApplicationContextRunner withService = runner.withBean(LlmService.class, () -> service);

        @Test
        @DisplayName("Should load the chat model with its settings and offer a ChatClient")
        void shouldSetUpChat() {
            when(service.loadModel(anyString(), any(), anyInt())).thenReturn("chat.gguf");
            withService.withConfiguration(AutoConfigurations.of(ChatClientAutoConfiguration.class))
                    .withPropertyValues(CHAT_PATH,
                            "spring.ai.llamaffm.chat.context-size=1024",
                            "spring.ai.llamaffm.chat.threads=3",
                            "spring.ai.llamaffm.chat.gpu-layers=9",
                            "spring.ai.llamaffm.chat.cpu-moe=true",
                            "spring.ai.llamaffm.chat.cpu-moe-layers=4",
                            "spring.ai.llamaffm.chat.moe-cache-mib=2048",
                            "spring.ai.llamaffm.chat.moe-cache-cpu-share=0.25",
                            "spring.ai.llamaffm.chat.thinking=false",
                            "spring.ai.llamaffm.chat.pool-size=2",
                            "spring.ai.llamaffm.chat.temperature=0.3",
                            "spring.ai.llamaffm.chat.min-p=0.2",
                            "spring.ai.llamaffm.chat.max-tokens=50",
                            "spring.ai.llamaffm.chat.stop-sequences=END,STOP")
                    .run(context -> {
                        assertThat(context).hasNotFailed().hasSingleBean(ChatClient.Builder.class)
                                .doesNotHaveBean(LlamaFFMEmbeddingModel.class);
                        verify(service).loadModel(eq("/models/chat.gguf"), config.capture(), eq(2));
                        assertThat(config.getValue().getContextSize()).isEqualTo(1024);
                        assertThat(config.getValue().getCpuThreads()).isEqualTo(3);
                        assertThat(config.getValue().getGpuLayers()).isEqualTo(9);
                        assertThat(config.getValue().isCpuMoe()).isTrue();
                        assertThat(config.getValue().getCpuMoeLayers()).isEqualTo(4);
                        assertThat(config.getValue().getMoeCacheMiB()).isEqualTo(2048);
                        assertThat(config.getValue().getMoeCacheCpuShare()).isEqualTo(0.25f);
                        assertThat(config.getValue().getBatchSize()).isEqualTo(ModelConfig.createDefault().getBatchSize());
                        assertThat(config.getValue().isEmbeddings()).isFalse();

                        LlamaFFMChatOptions options = context.getBean(LlamaFFMChatProperties.class).toOptions();
                        assertThat(options.getTemperature()).isEqualTo(0.3);
                        assertThat(options.getMinP()).isEqualTo(0.2f);
                        assertThat(options.getMaxTokens()).isEqualTo(50);
                        assertThat(options.getStopSequences()).isEqualTo(List.of("END", "STOP"));
                        assertThat(options.getSeed()).isNull();
                        assertThat(options.getThinking()).isFalse();
                    });
        }

        @Test
        @DisplayName("Should load the embedding model with embeddings turned on")
        void shouldSetUpEmbedding() {
            when(service.loadModel(anyString(), any())).thenReturn("embedding.gguf");
            withService.withPropertyValues(EMBEDDING_PATH, "spring.ai.llamaffm.embedding.truncate=true")
                    .run(context -> {
                        assertThat(context).hasNotFailed().doesNotHaveBean(LlamaFFMChatModel.class);
                        verify(service).loadModel(eq("/models/embedding.gguf"), config.capture());
                        assertThat(config.getValue().isEmbeddings()).isTrue();
                        assertThat(context.getBean(LlamaFFMEmbeddingModel.class).getDefaultOptions().getTruncate()).isTrue();
                    });
        }

        @Test
        @DisplayName("Should allow 10 calls per tool, unless the application sets a limit or uses another chat model")
        void shouldLimitToolCalls() {
            when(service.loadModel(anyString(), any())).thenReturn("chat.gguf");
            ApplicationContextRunner withTools = withService
                    .withConfiguration(AutoConfigurations.of(ToolCallingAutoConfiguration.class))
                    .withPropertyValues(CHAT_PATH);
            String limit = "spring.ai.tools.limits.max-calls-per-tool-default";

            withTools.run(context -> assertThat(callsPerTool(context)).isEqualTo(10));
            withTools.withPropertyValues(limit + "=25").run(context -> assertThat(callsPerTool(context)).isEqualTo(25));
            withTools.withInitializer(context -> context.getEnvironment().getPropertySources().addLast(
                            new SystemEnvironmentPropertySource("test-systemEnvironment",
                                    Map.of("SPRING_AI_TOOLS_LIMITS_MAXCALLSPERTOOLDEFAULT", "30"))))
                    .run(context -> assertThat(callsPerTool(context)).isEqualTo(30));
            withTools.withPropertyValues("spring.ai.model.chat=ollama")
                    .run(context -> assertThat(callsPerTool(context)).isEqualTo(DefaultToolCallingManager.DEFAULT_MAX_CALLS_PER_TOOL));
        }

        private static Integer callsPerTool(ApplicationContext context) {
            return context.getBean(ToolCallingProperties.class).getLimits().getMaxCallsPerToolDefault();
        }

        @Test
        @DisplayName("Should leave the chat model to the application if it defines one")
        void shouldBackOff() {
            withService.withPropertyValues(CHAT_PATH)
                    .withBean("mine", LlamaFFMChatModel.class, () -> new LlamaFFMChatModel(service, "mine.gguf"))
                    .run(context -> {
                        assertThat(context).hasSingleBean(LlamaFFMChatModel.class).hasBean("mine");
                        verify(service, never()).loadModel(anyString(), any());
                    });
        }
    }
}
