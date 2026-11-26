// RUN: %vrc-opt --split-input-file --udoncl-type-onnx-contrib-results %s | %FileCheck %s

// The importer types GatherBlockQuantized like its packed ui8 data and every
// node after it like that result. The pass gives the gather the element type
// of its scales and re-derives the results that copied the wrong type, while
// a Cast to ui8 and a Shape keep the types their attributes define.

module {
  func.func @embedding(%data: tensor<16x4xui8>, %ids: tensor<1x1xi64>,
                       %scales: tensor<16x1xf32>, %zero: tensor<16x1xui8>,
                       %weight: tensor<8xf32>, %past: tensor<1x8xf32>)
      -> (tensor<*xui8>, tensor<*xi64>, tensor<*xf32>) {
    %split = onnx.Constant dense<[4, 4]> : tensor<2xi64>
    %gathered = "onnx.Custom"(%data, %ids, %scales, %zero)
        <{function_name = "GatherBlockQuantized"}>
        {bits = 4 : si64, block_size = 32 : si64, domain_name = "com.microsoft",
         gather_axis = 0 : si64, quantize_axis = 1 : si64}
        : (tensor<16x4xui8>, tensor<1x1xi64>, tensor<16x1xf32>,
           tensor<16x1xui8>) -> tensor<*xui8>
    %normed = "onnx.Custom"(%gathered, %weight)
        <{function_name = "SimplifiedLayerNormalization"}>
        {domain_name = "", epsilon = 9.99999974E-6 : f32}
        : (tensor<*xui8>, tensor<8xf32>) -> tensor<*xui8>
    %sum = "onnx.Add"(%gathered, %normed)
        : (tensor<*xui8>, tensor<*xui8>) -> tensor<*xui8>
    %halves:2 = "onnx.Split"(%sum, %split) <{axis = 2 : si64}>
        : (tensor<*xui8>, tensor<2xi64>) -> (tensor<*xui8>, tensor<*xui8>)
    %cast = "onnx.Cast"(%sum) <{saturate = 1 : si64, to = ui8}>
        : (tensor<*xui8>) -> tensor<*xui8>
    %shape = "onnx.Shape"(%sum) <{start = 0 : si64}>
        : (tensor<*xui8>) -> tensor<*xi64>
    %joined = "onnx.Concat"(%past, %halves#1) <{axis = 1 : si64}>
        : (tensor<1x8xf32>, tensor<*xui8>) -> tensor<*xf32>
    "onnx.Return"(%cast, %shape, %joined)
        : (tensor<*xui8>, tensor<*xi64>, tensor<*xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @embedding
// CHECK: %[[G:.*]] = "onnx.Custom"({{.*}}) <{function_name = "GatherBlockQuantized"}> {{.*}} -> tensor<*xf32>
// CHECK: %[[N:.*]] = "onnx.Custom"(%[[G]], %{{.*}}) <{function_name = "SimplifiedLayerNormalization"}> {{.*}} : (tensor<*xf32>, tensor<8xf32>) -> tensor<*xf32>
// CHECK: %[[S:.*]] = "onnx.Add"(%[[G]], %[[N]]) : (tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
// CHECK: "onnx.Split"(%[[S]], %{{.*}}) {{.*}} -> (tensor<*xf32>, tensor<*xf32>)
// CHECK: "onnx.Cast"(%[[S]]) {{.*}} : (tensor<*xf32>) -> tensor<*xui8>
// CHECK: "onnx.Shape"(%[[S]]) {{.*}} : (tensor<*xf32>) -> tensor<*xi64>
// CHECK: "onnx.Concat"({{.*}}) {{.*}} : (tensor<1x8xf32>, tensor<*xf32>) -> tensor<*xf32>

// -----

// A gather that is also a graph output already has the declared float type,
// but its readers still have the type the importer copied from the data.

module {
  func.func @output(%data: tensor<16x4xui8>, %ids: tensor<1x1xi64>,
                    %scales: tensor<16x1xf32>, %zero: tensor<16x1xui8>,
                    %weight: tensor<8xf32>) -> (tensor<1x1x8xf32>, tensor<*xf32>) {
    %gathered = "onnx.Custom"(%data, %ids, %scales, %zero)
        <{function_name = "GatherBlockQuantized"}>
        {bits = 4 : si64, block_size = 32 : si64, domain_name = "com.microsoft",
         gather_axis = 0 : si64, quantize_axis = 1 : si64}
        : (tensor<16x4xui8>, tensor<1x1xi64>, tensor<16x1xf32>,
           tensor<16x1xui8>) -> tensor<1x1x8xf32>
    %normed = "onnx.Custom"(%gathered, %weight)
        <{function_name = "SimplifiedLayerNormalization"}>
        {domain_name = "", epsilon = 9.99999974E-6 : f32}
        : (tensor<1x1x8xf32>, tensor<8xf32>) -> tensor<*xui8>
    %joined = "onnx.Concat"(%gathered, %normed) <{axis = 2 : si64}>
        : (tensor<1x1x8xf32>, tensor<*xui8>) -> tensor<*xf32>
    "onnx.Return"(%gathered, %joined) : (tensor<1x1x8xf32>, tensor<*xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @output
// CHECK: "onnx.Custom"({{.*}}) <{function_name = "SimplifiedLayerNormalization"}> {{.*}} -> tensor<*xf32>

// -----

// The same holds two nodes further: an Add that is a graph output.

module {
  func.func @chain(%data: tensor<16x4xui8>, %ids: tensor<1x1xi64>,
                   %scales: tensor<16x1xf32>, %zero: tensor<16x1xui8>,
                   %weight: tensor<8xf32>) -> tensor<1x1x8xf32> {
    %gathered = "onnx.Custom"(%data, %ids, %scales, %zero)
        <{function_name = "GatherBlockQuantized"}>
        {bits = 4 : si64, block_size = 32 : si64, domain_name = "com.microsoft",
         gather_axis = 0 : si64, quantize_axis = 1 : si64}
        : (tensor<16x4xui8>, tensor<1x1xi64>, tensor<16x1xf32>,
           tensor<16x1xui8>) -> tensor<*xui8>
    %sum = "onnx.Add"(%gathered, %gathered)
        : (tensor<*xui8>, tensor<*xui8>) -> tensor<1x1x8xf32>
    %normed = "onnx.Custom"(%sum, %weight)
        <{function_name = "SimplifiedLayerNormalization"}>
        {domain_name = "", epsilon = 9.99999974E-6 : f32}
        : (tensor<1x1x8xf32>, tensor<8xf32>) -> tensor<*xui8>
    "onnx.Return"(%sum) : (tensor<1x1x8xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @chain
// CHECK: "onnx.Custom"({{.*}}) <{function_name = "SimplifiedLayerNormalization"}> {{.*}} -> tensor<*xf32>
