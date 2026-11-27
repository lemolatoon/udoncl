#ifndef UDONCL_DEBUG_H
#define UDONCL_DEBUG_H

#include <udoncl/string.h>

/*
 * Write a udon_string_t to the Unity console with UnityEngine.Debug.Log,
 * LogWarning or LogError. The string is the System.Object message of the
 * extern. UdonCL recognizes the names in Host C; there is no definition to
 * link.
 *
 * A native build has no Unity console: the native program that links the
 * Host defines these functions, for example to record the messages.
 */
void udonDebugLog(udon_string_t message);
void udonDebugLogWarning(udon_string_t message);
void udonDebugLogError(udon_string_t message);

#endif
