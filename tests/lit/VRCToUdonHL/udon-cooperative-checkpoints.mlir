// RUN: %python %S/Inputs/long-host-function.py > %t
// RUN: %vrc-opt --vrc-insert-udon-cooperative-checkpoints %t > %t.21
// RUN: %FileCheck %s --check-prefix=INSERT1 < %t.21
// RUN: %FileCheck %s --check-prefix=INSERT2 < %t.21
// RUN: %vrc-opt --vrc-insert-udon-cooperative-checkpoints --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime %t > %t.22
// RUN: %FileCheck %s --check-prefix=PREPARE '--implicit-check-not=__udoncl_async_object_2_state' '--implicit-check-not=__udoncl_async_object_3_state' '--implicit-check-not=__udoncl_async_object_4_state' < %t.22
// RUN: %vrc-opt --vrc-insert-udon-cooperative-checkpoints --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime --vrc-lower-udon-async-runtime %t > %t.23
// RUN: %FileCheck %s --check-prefix=LOWER '--implicit-check-not=vrc.event_as_async' '--implicit-check-not=__udoncl_async_object_2_state' '--implicit-check-not=__udoncl_async_object_3_state' '--implicit-check-not=__udoncl_async_object_4_state' < %t.23
// RUN: %FileCheck %s --check-prefix=CHECKPOINTS < %t.22
// RUN: %FileCheck %s --check-prefix=NO-STATE --implicit-check-not=__udoncl_async_object_2_state --implicit-check-not=__udoncl_async_object_3_state --implicit-check-not=__udoncl_async_object_4_state < %t.22
// RUN: %FileCheck %s --check-prefix=NO-STATE --implicit-check-not=__udoncl_async_object_2_state --implicit-check-not=__udoncl_async_object_3_state --implicit-check-not=__udoncl_async_object_4_state < %t.23

// INSERT1-COUNT-3: vrc.cooperative_checkpoint
// INSERT1-NOT: vrc.cooperative_checkpoint
// INSERT2-COUNT-3: vrc.await
// INSERT2-NOT: vrc.await
// PREPARE-DAG: vrc.async_checkpoint_routes
// LOWER-DAG: udonhl.async_enter
// CHECKPOINTS-COUNT-3: vrc.event_as_async {{.*}}vrc.async_result_object_ids = array<i32: {{[0-9]+}}>, vrc.cooperative_checkpoint
// CHECKPOINTS-NOT: vrc.event_as_async {{.*}}vrc.cooperative_checkpoint
// NO-STATE: vrc.async_checkpoint_routes
