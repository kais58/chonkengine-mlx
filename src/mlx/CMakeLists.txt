add_library(chonkengine_constrained_round STATIC ../engine/constrained_round.cpp)
chonkengine_internal_includes(chonkengine_constrained_round)
target_link_libraries(chonkengine_constrained_round PUBLIC chonkengine_text)

add_library(chonkengine_engine STATIC engine.cpp worker.cpp)
chonkengine_internal_includes(chonkengine_engine)
target_compile_definitions(chonkengine_engine PRIVATE
  CHONK_MLX_PYTHON="${Python3_EXECUTABLE}"
  CHONK_MLX_WORKER="${CMAKE_CURRENT_SOURCE_DIR}/worker.py")
target_link_libraries(chonkengine_engine PUBLIC chonkengine_text Threads::Threads
  PRIVATE chonkengine_constrained_round chonkengine::json)
