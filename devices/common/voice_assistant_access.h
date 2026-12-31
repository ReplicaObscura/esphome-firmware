// Protected members of ESPHome's voice assistant that satellite1.yaml needs to play
// the answers itself, and that have no setting. The class is final, so a subclass
// can't reach them. An explicit template instantiation may name them. If ESPHome
// renames one, the build fails.
#pragma once

#include "esphome/components/voice_assistant/voice_assistant.h"

namespace voice_assistant_access {

using esphome::voice_assistant::VoiceAssistant;

template<typename Tag, typename Tag::Member MEMBER> struct Expose {
  friend typename Tag::Member member(Tag) { return MEMBER; }
};

// The answer's address, known before the answer is
struct AnswerUrl {
  using Member = std::string VoiceAssistant::*;
  friend Member member(AnswerUrl);
};
template struct Expose<AnswerUrl, &VoiceAssistant::tts_response_url_>;

// Listen again after the answer
struct ContinueConversation {
  using Member = bool VoiceAssistant::*;
  friend Member member(ContinueConversation);
};
template struct Expose<ContinueConversation, &VoiceAssistant::continue_conversation_>;

// The answer is already playing, so ESPHome doesn't start it
struct StartedStreaming {
  using Member = bool VoiceAssistant::*;
  friend Member member(StartedStreaming);
};
template struct Expose<StartedStreaming, &VoiceAssistant::started_streaming_tts_>;

// How far the answer is: URL_SENT = on its way, FINISHED ends the turn
struct Response {
  using Member = esphome::voice_assistant::MediaPlayerResponseState VoiceAssistant::*;
  friend Member member(Response);
};
template struct Expose<Response, &VoiceAssistant::media_player_response_state_>;

inline std::string &answer_url(VoiceAssistant *va) { return va->*member(AnswerUrl{}); }
inline bool &continue_conversation(VoiceAssistant *va) { return va->*member(ContinueConversation{}); }
inline bool &started_streaming(VoiceAssistant *va) { return va->*member(StartedStreaming{}); }
inline esphome::voice_assistant::MediaPlayerResponseState &response(VoiceAssistant *va) {
  return va->*member(Response{});
}

}  // namespace voice_assistant_access
