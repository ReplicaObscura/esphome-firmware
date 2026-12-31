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

// Whether the microphone is on, and the way to turn it off without ending the turn
struct CurrentState {
  using Member = esphome::voice_assistant::State VoiceAssistant::*;
  friend Member member(CurrentState);
};
template struct Expose<CurrentState, &VoiceAssistant::state_>;

struct SetState {
  using Member = void (VoiceAssistant::*)(esphome::voice_assistant::State, esphome::voice_assistant::State);
  friend Member member(SetState);
};
template struct Expose<SetState, &VoiceAssistant::set_state_>;

inline std::string &answer_url(VoiceAssistant *va) { return va->*member(AnswerUrl{}); }
inline bool &continue_conversation(VoiceAssistant *va) { return va->*member(ContinueConversation{}); }
inline bool &started_streaming(VoiceAssistant *va) { return va->*member(StartedStreaming{}); }
inline esphome::voice_assistant::MediaPlayerResponseState &response(VoiceAssistant *va) {
  return va->*member(Response{});
}

// Stops listening and has Home Assistant answer what it heard so far. ESPHome's own
// stop throws that away.
inline bool end_of_request(VoiceAssistant *va) {
  using esphome::voice_assistant::State;
  auto *home_assistant = va->get_api_connection();
  if (home_assistant == nullptr || va->*member(CurrentState{}) != State::STREAMING_MICROPHONE) return false;
  esphome::api::VoiceAssistantAudio end;
  end.end = true;
  if (!home_assistant->send_message(end)) return false;
  (va->*member(SetState{}))(State::STOP_MICROPHONE, State::AWAITING_RESPONSE);
  return true;
}

}  // namespace voice_assistant_access
