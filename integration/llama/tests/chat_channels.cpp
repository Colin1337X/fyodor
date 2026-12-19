// Compile with a C++17 compiler. No runtime DLLs or model are needed.
#include "../chat_channels.h"
#include <cassert>

int main() {
    const std::string line="before <|channel>thought\ninternal\n<channel|>Paris";
    for (size_t n=0;n<=line.size();++n) {
        chat_channels c;
        auto first=c.accept(line.substr(0,n));
        auto last=c.accept(line.substr(n),true);
        assert(first+last=="before Paris");
    }
    chat_channels c;
    assert(c.accept("a<|channel>thought\n<channel|>b<|channel>thought")== "ab");
    assert(c.accept("unfinished",true).empty());
    chat_channels plain;
    assert(plain.accept("plain <|chan")=="plain ");
    assert(plain.accept("",true)=="<|chan");
}
