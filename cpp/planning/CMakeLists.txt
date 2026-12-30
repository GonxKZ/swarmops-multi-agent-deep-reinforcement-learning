add_library(
  swarmops_planning STATIC src/cooperative.cpp src/inheritance.cpp src/prioritized.cpp src/scene.cpp src/search.cpp
                           src/shortest.cpp
)
target_include_directories(swarmops_planning PUBLIC include)
target_link_libraries(swarmops_planning PUBLIC swarmops_core)

foreach(topic IN ITEMS cooperative inheritance prioritized search shortest)
  swarmops_test(planning_${topic} tests/${topic}.cpp swarmops_planning)
endforeach()
