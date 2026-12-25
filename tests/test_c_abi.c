/**
 * @file test_c_abi.c
 * @brief The C interface from C99, through the shared library, as another language would use it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hnsw_lite_c.h"

static int failures = 0;
#define CHECK(x) ((x) ? (void)0 : (void)(++failures, printf("FAILED line %d: %s (%s)\n", __LINE__, #x, hnsw_lite_last_error())))

int main(void) {
    hnsw_lite_index* index = NULL;
    hnsw_lite_collection* docs = NULL;
    float vectors[100 * 4];
    uint64_t ids[100], found[3];
    float distances[3];
    size_t i, count = 0;
    char* text = NULL;

    CHECK(hnsw_lite_abi_version() == HNSW_LITE_C_ABI_VERSION);
    CHECK(strcmp(hnsw_lite_last_error(), "") == 0);
    CHECK(hnsw_lite_index_create(HNSW_LITE_HNSW, 4, HNSW_LITE_L2, "{\"M\": 8}", &index) == HNSW_LITE_OK);
    for (i = 0; i < 100; ++i) {
        ids[i] = 1000 + i;
        vectors[4 * i] = (float)i;
        vectors[4 * i + 1] = vectors[4 * i + 2] = vectors[4 * i + 3] = 0.5f;
    }
    CHECK(hnsw_lite_index_add_batch(index, ids, vectors, 100, 4, NULL, 0) == HNSW_LITE_OK);
    CHECK(hnsw_lite_index_size(index) == 100);
    CHECK(hnsw_lite_index_search(index, vectors + 4 * 42, 4, 3, 0, NULL, found, distances, &count) == HNSW_LITE_OK);
    CHECK(count == 3 && found[0] == 1042 && distances[0] == 0.0f && distances[1] == 1.0f);
    CHECK(hnsw_lite_index_search(index, vectors, 3, 3, 0, NULL, found, distances, &count) == HNSW_LITE_INVALID_ARGUMENT);
    CHECK(strlen(hnsw_lite_last_error()) > 0);
    CHECK(hnsw_lite_index_call(index, "info", NULL, &text) == HNSW_LITE_OK && strstr(text, "\"vectors\":100") != NULL);
    hnsw_lite_string_free(text);
    hnsw_lite_index_free(index);

    CHECK(hnsw_lite_collection_open(NULL, "{\"dim\": 2, \"maintenance\": \"manual\"}", &docs) == HNSW_LITE_OK);
    CHECK(hnsw_lite_collection_call(docs, "upsert", "{\"documents\": [{\"id\": 1, \"vector\": [1, 0], \"text\": \"red apple\"}, {\"id\": 2, \"vector\": [0, 1], \"text\": \"green pear\"}]}", &text) == HNSW_LITE_OK);
    hnsw_lite_string_free(text);
    CHECK(hnsw_lite_collection_size(docs) == 2);
    CHECK(hnsw_lite_collection_call(docs, "search", "{\"text\": \"pear\", \"k\": 1, \"with_text\": true}", &text) == HNSW_LITE_OK && strstr(text, "green pear") != NULL);
    hnsw_lite_string_free(text);
    text = NULL;
    CHECK(hnsw_lite_collection_call(docs, "search", "{\"text\": 5}", &text) == HNSW_LITE_INVALID_ARGUMENT && text == NULL);
    hnsw_lite_collection_free(docs);

    printf(failures ? "%d checks failed\n" : "C interface: all checks passed\n", failures);
    return failures != 0;
}
