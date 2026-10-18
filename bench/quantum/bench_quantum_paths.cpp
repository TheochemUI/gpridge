// SPDX-License-Identifier: MIT
#include <gpr_optim/QuantumPotentialPath.h>
#include <gpr_optim/QuantumGaussianSegments.h>
#include <gpr_optim/QuantumGaussianTwistedRestriction.h>
#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>

using namespace gpr::quantum;
using DenseMatrix=Eigen::MatrixXd;
using DenseVector=Eigen::VectorXd;

int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);
    int rank=0,ranks=0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        if (!rank) std::cout<<"family,ranks,threads,dimension,nodes,full_force,action,sampled_barrier,energy_calls,hessian_calls,transverse_negative,log_normalized_cofactor,seconds\n";
        for (bool periodic : {false,true}) for (int dimension : {1,2,8,32}) for (int count : {24,48}) {
            DenseVector masses(dimension);
            for (int i=0;i<dimension;++i) masses[i]=1+.2*i;
            MassMetric metric(masses,DenseVector::Zero(dimension));
            PathPotential potential;
            potential.evaluate=[periodic](const DenseVector &x) {
                PotentialEvaluation point;
                const double a=x[0]*x[0]-1;
                point.energy=periodic?1-std::cos(x[0]):a*a;
                point.gradient=DenseVector::Zero(x.size());
                point.gradient[0]=periodic?std::sin(x[0]):4*x[0]*a;
                for (Eigen::Index i=1;i<x.size();++i) {
                    const double c=.25/(i+1),w=1+.1*i,b=x[i]-c*(periodic?std::sin(x[0]):x[0]);
                    point.energy+=.5*w*w*b*b;
                    point.gradient[0]-=w*w*c*(periodic?std::cos(x[0]):1)*b;
                    point.gradient[i]=w*w*b;
                }
                return point;
            };
            potential.hessian=[periodic](const DenseVector &x) {
                DenseMatrix h=DenseMatrix::Zero(x.size(),x.size());
                h(0,0)=periodic?std::cos(x[0]):12*x[0]*x[0]-4;
                for (Eigen::Index i=1;i<x.size();++i) {
                    const double c=.25/(i+1),w=1+.1*i;
                    h(0,0)+=w*w*(periodic?c*c*std::pow(std::cos(x[0]),2)+c*std::sin(x[0])*(x[i]-c*std::sin(x[0])):c*c);
                    h(i,i)=w*w;
                    h(0,i)=h(i,0)=-w*w*c*(periodic?std::cos(x[0]):1);
                }
                return h;
            };
            PotentialPathOptions options;
            options.duration=8;options.hbar=.1;options.forceTolerance=1e-8;
            options.maximumStep=.3;options.maximumIterations=64;
            std::vector<DenseVector> initial;
            PathConstraints constraints;
            double norm=0;
            for (int j=0;j<count;++j) {
                const double t=(j-.5*(count-1))*options.duration/count;
                const double x=periodic?4*std::atan(std::exp(t)):std::tanh(std::sqrt(2.)*t);
                const double v=periodic?2/std::cosh(t):1-x*x;
                DenseVector point(dimension),direction(dimension);
                point[0]=x;direction[0]=v;
                for (int i=1;i<dimension;++i) {point[i]=.25*(periodic?std::sin(x):x)/(i+1);direction[i]=.25*v*(periodic?std::cos(x):1)/(i+1);}
                initial.push_back(metric.weighted(point));
                direction=direction.cwiseProduct(metric.roots());
                constraints.normals.push_back(direction);
                norm+=direction.squaredNorm();
            }
            constraints.target=DenseVector::Zero(1);
            DenseVector normal(count*dimension);
            for (int j=0;j<count;++j) {
                constraints.normals[j]/=std::sqrt(norm);
                constraints.target+=constraints.normals[j].transpose()*initial[j];
                normal.segment(j*dimension,dimension)=constraints.normals[j];
            }
            AffinePathBoundary boundary{-DenseMatrix::Identity(dimension,dimension),DenseVector::Zero(dimension)};
            if (periodic) {boundary.twist.setIdentity();boundary.offset[0]=2*std::numbers::pi*metric.roots()[0];}
            MPI_Barrier(MPI_COMM_WORLD);
            const auto start=std::chrono::steady_clock::now();
            const auto result=optimizePotentialPath(initial,metric,potential,boundary,constraints,options);
            if (!result.converged) throw std::runtime_error(result.failure);
            std::vector<gaussian::Segment> segments;
            const double h=options.duration/count;
            for (int j=0;j<count;++j) {
                const DenseVector next=j+1<count?result.path[j+1]:DenseVector(boundary.twist*result.path.front()+boundary.offset);
                segments.push_back(gaussian::exactSegment(metric.hessian(potential.hessian(metric.physical(.5*(result.path[j]+next)))),h));
            }
            const auto transverse=gaussian::restrictedTraceDeterminant(segments,boundary.twist,normal);
            transverse.logPositiveDensity(options.hbar);
            const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            double values[4]={result.action,result.fullForce,static_cast<double>(result.evaluations),*transverse.logAbsNormalizedDet};
            double lo[4],hi[4];
            MPI_Allreduce(values,lo,4,MPI_DOUBLE,MPI_MIN,MPI_COMM_WORLD);
            MPI_Allreduce(values,hi,4,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
            for (int i=0;i<4;++i)
                if (hi[i]-lo[i]>1e-12*std::max(1.,std::abs(hi[i]))) throw std::runtime_error("Rank invariance failed");
            if (!rank) {
                const auto bounds=std::minmax_element(result.energies.begin(),result.energies.end());
                std::cout<<std::setprecision(17)<<(periodic?"periodic_cosine":"quartic_bath")<<','<<ranks<<','<<(std::getenv("OMP_NUM_THREADS")?std::getenv("OMP_NUM_THREADS"):"unset")<<','<<dimension<<','<<count<<','<<result.fullForce<<','<<result.action<<','<<*bounds.second-*bounds.first<<','<<result.evaluations<<','<<result.hessianEvaluations<<','<<transverse.inertia.negative<<','<<*transverse.logAbsNormalizedDet<<','<<seconds<<'\n';
            }
        }
        MPI_Finalize();return 0;
    } catch(const std::exception &failure) {
        std::cerr<<"rank "<<rank<<": "<<failure.what()<<'\n';
        MPI_Abort(MPI_COMM_WORLD,1);return 1;
    }
}
