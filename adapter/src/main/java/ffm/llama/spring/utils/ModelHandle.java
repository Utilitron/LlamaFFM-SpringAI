package ffm.llama.spring.utils;

import java.nio.file.Paths;
import java.util.Objects;

/**
 * Type-safe identifier for GGUF models.
 * 
 * This class ensures consistent model identification throughout the application by:
 * - Normalizing paths to filenames at construction time
 * - Preventing accidental use of full paths where filenames are expected
 * - Providing value-based equality for cache keys and comparisons
 */
public final class ModelHandle {
    
    private final String ggufFileName;
    
    /**
     * Private constructor - use factory methods instead.
     */
    private ModelHandle(String ggufFileName) {
        if (ggufFileName == null || ggufFileName.isBlank()) {
            throw new IllegalArgumentException("Model filename cannot be null or empty");
        }
        
        // Validate it's a filename, not a path
        if (ggufFileName.contains("/") || ggufFileName.contains("\\")) {
            throw new IllegalArgumentException(
                "ModelHandle should contain filename only, not a path. " +
                "Use ModelHandle.fromPath() to normalize. Got: " + ggufFileName
            );
        }
        
        this.ggufFileName = ggufFileName;
    }
    
    /**
     * Create a ModelHandle from a file path.
     * Extracts the filename from the path automatically.
     * 
     * @param path Full path or just filename (e.g., "/models/llama3.gguf" or "llama3.gguf")
     * @return ModelHandle with normalized filename
     */
    public static ModelHandle fromPath(String path) {
        Objects.requireNonNull(path, "Model path cannot be null");
        String filename = Paths.get(path).getFileName().toString();
        return new ModelHandle(filename);
    }
    
    /**
     * Create a ModelHandle from a filename.
     * The filename must not contain path separators.
     * 
     * @param filename Model filename (e.g., "llama3.gguf")
     * @return ModelHandle
     * @throws IllegalArgumentException if filename contains path separators
     */
    public static ModelHandle fromFilename(String filename) {
        return new ModelHandle(filename);
    }
    
    /**
     * Get the model filename.
     * 
     * @return GGUF filename without path
     */
    public String getFileName() {
        return ggufFileName;
    }
    
    /**
     * Returns the filename for use in string contexts.
     */
    @Override
    public String toString() {
        return ggufFileName;
    }
    
    /**
     * Value-based equality - two ModelHandles are equal if they have the same filename.
     */
    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof ModelHandle that)) return false;
        return ggufFileName.equals(that.ggufFileName);
    }
    
    /**
     * Hash code based on filename for use in collections.
     */
    @Override
    public int hashCode() {
        return ggufFileName.hashCode();
    }
}
