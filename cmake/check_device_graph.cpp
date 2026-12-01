#include <infini/rt.h>

// Both build systems compile and link this probe without running it.
namespace rt = infini::rt::runtime;

int main() {
    rt::Stream stream = nullptr;
    rt::Graph graph = nullptr;
    rt::GraphExec exec = nullptr;
    rt::StreamBeginCapture(stream, rt::StreamCaptureMode::kStreamCaptureModeRelaxed);
    rt::StreamEndCapture(stream, &graph);
    rt::GraphInstantiate(&exec, graph);
    rt::GraphLaunch(exec, stream);
    rt::StreamSynchronize(stream);
    rt::GraphExecDestroy(exec);
    rt::GraphDestroy(graph);
    return 0;
}
