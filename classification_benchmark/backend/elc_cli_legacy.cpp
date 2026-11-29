#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include "../vendor/cart_elc/include/ELCClassifier.h"
template<class T> void read_array(std::ifstream& f, std::vector<T>& a) {
    f.read(reinterpret_cast<char*>(a.data()), a.size()*sizeof(T));
    if (!f) throw std::runtime_error("truncated binary input");
}
int main(int argc,char**argv) {
    try {
        if(argc!=7) throw std::runtime_error("input output dot depth combinations threads");
        std::ifstream in(argv[1],std::ios::binary);
        int n=0,d=0,m=0;
        in.read(reinterpret_cast<char*>(&n),4);
        in.read(reinterpret_cast<char*>(&d),4);
        in.read(reinterpret_cast<char*>(&m),4);
        if(!in || n<2 || d<1 || m<1 || n>100000 || d>10000) throw std::runtime_error("invalid dimensions");
        std::vector<float> X(static_cast<size_t>(n)*d),Q(static_cast<size_t>(m)*d);
        std::vector<int> y(n);
        read_array(in,X);read_array(in,y);read_array(in,Q);
        int depth=std::stoi(argv[4]),r=std::stoi(argv[5]),threads=std::stoi(argv[6]);
        if(depth<1 || r<1 || r>d || r>=n || threads<1) throw std::runtime_error("invalid parameters");
        // Suppress upstream debug matrix printing without changing the model.
        std::cout.setstate(std::ios_base::failbit);
        ELCClassifier model(depth,r,threads,"gini");
        model.fit(X.data(),n,y.data(),d);
        int* pred=model.predict(Q.data(),m,d);
        std::ofstream out(argv[2],std::ios::binary);
        out.write(reinterpret_cast<char*>(pred),static_cast<size_t>(m)*sizeof(int));
        delete[] pred;
        std::ofstream dot(argv[3]);dot<<model.getDot();
        return (!out || !dot)?3:0;
    } catch(const std::exception&e) {std::cerr<<e.what()<<std::endl;return 2;}
}

