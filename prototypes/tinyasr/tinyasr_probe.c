#include <stdio.h>
#include <stdlib.h>

#include "tinyasr.h"

static int load_audio(const char *path, float **audio_out, size_t *samples_out) {
    char command[4096];
    if (snprintf(command, sizeof(command),
                 "ffmpeg -v error -i '%s' -f f32le -ac 1 -ar 16000 pipe:1",
                 path) >= (int)sizeof(command)) {
        fprintf(stderr, "WAV path is too long.\n");
        return 0;
    }
    FILE *pipe = popen(command, "r");
    if (!pipe) {
        perror("popen ffmpeg");
        return 0;
    }
    size_t capacity = 16000 * 10;
    size_t samples = 0;
    float *audio = malloc(capacity * sizeof(*audio));
    if (!audio) {
        pclose(pipe);
        return 0;
    }
    for (;;) {
        if (samples == capacity) {
            capacity *= 2;
            float *resized = realloc(audio, capacity * sizeof(*audio));
            if (!resized) {
                free(audio);
                pclose(pipe);
                return 0;
            }
            audio = resized;
        }
        size_t count = fread(audio + samples, sizeof(*audio), capacity - samples, pipe);
        samples += count;
        if (count == 0) {
            break;
        }
    }
    int status = pclose(pipe);
    if (status != 0 || samples == 0) {
        fprintf(stderr, "ffmpeg could not read the audio (status=%d).\n", status);
        free(audio);
        return 0;
    }
    *audio_out = audio;
    *samples_out = samples;
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 5 || argc > 6) {
        fprintf(stderr, "Usage: %s MODEL.tzf VAD.onnx AUDIO.wav LANGUAGE [BEAM]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *vad_path = argv[2];
    const char *audio_path = argv[3];
    const char *language = argv[4];
    unsigned beam = argc == 6 ? (unsigned)strtoul(argv[5], NULL, 10) : 4;
    char error[512] = {0};
    tinyasr_models *models = tinyasr_load_file(model_path, vad_path, error, sizeof(error));
    if (!models) {
        fprintf(stderr, "tinyasr_load_file failed: %s\n", error);
        return 1;
    }
    float *audio = NULL;
    size_t samples = 0;
    if (!load_audio(audio_path, &audio, &samples)) {
        tinyasr_free(models);
        return 1;
    }
    tinyasr_file *file = tinyasr_file_new(models, language, beam, error, sizeof(error));
    if (!file) {
        fprintf(stderr, "tinyasr_file_new failed: %s\n", error);
        free(audio);
        tinyasr_free(models);
        return 1;
    }
    tinyasr_file_push(file, audio, samples);
    tinyasr_file_finish(file);
    const char *result;
    while ((result = tinyasr_file_next(file)) != NULL) {
        puts(result);
    }
    tinyasr_file_free(file);
    free(audio);
    tinyasr_free(models);
    return 0;
}
