add_library(swarmops_core STATIC src/grid.cpp src/pool.cpp src/random.cpp src/routes.cpp)
target_include_directories(swarmops_core PUBLIC include)
target_link_libraries(swarmops_core PUBLIC swarmops_options Threads::Threads)

swarmops_module(_core bind/module.cpp swarmops_core)

foreach(topic IN ITEMS interface grid pool random routes)
  swarmops_test(core_${topic} tests/${topic}.cpp swarmops_core)
endforeach()
swarmops_fuzzer(core_fuzz tests/fuzz.cpp swarmops_core)
