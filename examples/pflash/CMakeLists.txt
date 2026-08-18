# experimental PFlash prototype (speculative prefill)
set(TARGET llama-pflash)

add_executable(${TARGET} llama-pflash.cpp pflash_scorer.cpp)

target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

install(TARGETS ${TARGET} RUNTIME DESTINATION bin)
