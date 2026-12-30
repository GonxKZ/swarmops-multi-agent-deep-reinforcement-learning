add_library(
  swarmops_engine STATIC
  src/conflicts.cpp
  src/copies.cpp
  src/counters.cpp
  src/engine.cpp
  src/game.cpp
  src/observe.cpp
  src/orders.cpp
  src/state.cpp
  src/step.cpp
)
target_include_directories(swarmops_engine PUBLIC include)
target_link_libraries(swarmops_engine PUBLIC swarmops_core)

swarmops_module(_engine bind/module.cpp swarmops_engine)

foreach(topic IN ITEMS copies golden rules steps threads)
  swarmops_test(engine_${topic} tests/${topic}.cpp swarmops_engine)
endforeach()
swarmops_fuzzer(engine_fuzz_copies tests/fuzz_copies.cpp swarmops_engine)
swarmops_fuzzer(engine_fuzz_play tests/fuzz_play.cpp swarmops_engine)

# The golden values again, with everything compiled without optimising, and for processors that not everybody has.
if(SWARMOPS_TESTS AND CMAKE_BUILD_TYPE STREQUAL "Release")
  foreach(library IN ITEMS swarmops_core swarmops_engine)
    get_target_property(folder ${library} SOURCE_DIR)
    get_target_property(files ${library} SOURCES)
    list(TRANSFORM files PREPEND "${folder}/")
    list(APPEND sources ${files})
  endforeach()
  foreach(option IN ITEMS -O0 -march=x86-64-v3)
    string(MAKE_C_IDENTIFIER ${option} name)
    add_library(swarmops_engine${name} STATIC ${sources})
    target_include_directories(
      swarmops_engine${name}
      PUBLIC $<TARGET_PROPERTY:swarmops_core,INTERFACE_INCLUDE_DIRECTORIES>
             $<TARGET_PROPERTY:swarmops_engine,INTERFACE_INCLUDE_DIRECTORIES>
    )
    target_link_libraries(swarmops_engine${name} PUBLIC swarmops_options Threads::Threads)
    target_compile_options(swarmops_engine${name} PUBLIC ${option})
    swarmops_test(engine_golden${name} tests/golden.cpp swarmops_engine${name})
  endforeach()
endif()
