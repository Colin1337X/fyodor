#pragma once
#include <string>

// Gemma can emit a reasoning channel even for a short answer. Delimiters
// can straddle pieces. Only the final response goes to the terminal/history.
class chat_channels {
    std::string pending;
    bool hidden=false;
public:
    std::string accept(const std::string &piece, bool end=false) {
        static const std::string begin="<|channel>thought", close="<channel|>";
        pending+=piece;
        std::string visible;
        for (;;) {
            const auto &tag=hidden?close:begin;
            const auto pos=pending.find(tag);
            if (pos==std::string::npos) {
                size_t keep=0;
                if (!end) {
                    for (size_t n=1;n<tag.size() && n<=pending.size();++n)
                        if (!pending.compare(pending.size()-n,n,tag,0,n)) keep=n;
                }
                if (!hidden) visible.append(pending,0,pending.size()-keep);
                pending.erase(0,pending.size()-keep);
                return visible;
            }
            if (!hidden) visible.append(pending,0,pos);
            pending.erase(0,pos+tag.size());
            hidden=!hidden;
        }
    }
};
