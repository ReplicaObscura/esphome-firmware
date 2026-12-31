// Two protected members of ESPHome's voice assistant that satellite1.yaml has to
// change, and that have no setting: the answer's address and whether to listen
// again after it. The class is final, so a subclass can't reach them. An explicit
// template instantiation may name them. If ESPHome renames one, the build fails.
#pragma once

#include "esphome/components/voice_assistant/voice_assistant.h"

namespace voice_assistant_access {

using esphome::voice_assistant::VoiceAssistant;

template<typename Tag, typename Tag::Member MEMBER> struct Expose {
  friend typename Tag::Member member(Tag) { return MEMBER; }
};

struct AnswerUrl {
  using Member = std::string VoiceAssistant::*;
  friend Member member(AnswerUrl);
};
template struct Expose<AnswerUrl, &VoiceAssistant::tts_response_url_>;

struct ListenAgain {
  using Member = bool VoiceAssistant::*;
  friend Member member(ListenAgain);
};
template struct Expose<ListenAgain, &VoiceAssistant::continue_conversation_>;

inline std::string &answer_url(VoiceAssistant *va) { return va->*member(AnswerUrl{}); }
inline bool &listen_again(VoiceAssistant *va) { return va->*member(ListenAgain{}); }

}  // namespace voice_assistant_access
