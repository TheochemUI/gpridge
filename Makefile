# Just a helper
RM := rm -rf

# List of libraries and additional header files
LIBS_PATHS := -L./googletest/googletest/build/lib
INCS_PATHS := -I./googletest/googletest/include
LIBS := -lgtest -lgtest_main -lpthread
INCL :=

# Compiler options
CXXFLAGS := -O3 -std=c++11

# Additional options
EXTRA_OPTS :=

# Name of the compiled executable
EXE_NAME := gpr.out

# List of source files
SRCS := \
	tests/gpr/AtomicDimerTest.cpp \
	tests/LBFGSTest.cpp \
	tests/LikGaussianTest.cpp \
	tests/GradientTest.cpp \
	tests/SexpAtTest.cpp \
	tests/PriorGaussianTest.cpp \
	tests/PriorLogUnifTest.cpp \
	tests/PriorSqrttTest.cpp \
	tests/PriorTTest.cpp \
	tests/DistanceTest.cpp \
	tests/FieldTest.cpp \
	tests/FileManagerTest.cpp \
   	tests/MatrixTest.cpp \
	tests/SetupTest.cpp \
	tests/GPDimerTest.cpp \
	tests/VectorTest.cpp \
	tests/GaussianProcessRegressionTest.cpp \
	backend/Vector.cpp \
	backend/Matrix.cpp \
	managers/io/FileManager.cpp \
	gpr/AtomicDimer.cpp \
	gpr/ml/GaussianProcessRegression.cpp \
	gpr/dimer/LBFGS.cpp \
	gpr/covariance_functions/SexpAt.cpp \
	gpr/covariance_functions/GPCF_constant.cpp \
	gpr/gp_cov.cpp \
	gpr/observation_models/LikGaussian.cpp \
	gpr/auxiliary/Setup.cpp \
	gpr/auxiliary/GPDimer.cpp \
	gpr/auxiliary/Distance.cpp \
	gpr/auxiliary/Gradient.cpp \
	gpr/prior/PriorUnif.cpp \
	gpr/prior/PriorLogUnif.cpp \
	gpr/prior/PriorGaussian.cpp \
	gpr/prior/PriorSqrtt.cpp \
	gpr/prior/PriorT.cpp \
	main.cpp

# Filter of source files
FILTER :=

# Directory for object files
OBJDIR = ./obj

# Object files
OBJECTS = $(patsubst %.cpp, $(OBJDIR)/%.o,$(SRCS))

# All Target
all: $(OBJECTS) make_exec

$(OBJECTS): | obj

# Create all necessary directories for the object files
obj:
	@mkdir -p $(OBJDIR)
	@mkdir -p $(OBJDIR)/backend
	@mkdir -p $(OBJDIR)/tests
	@mkdir -p $(OBJDIR)/tests/gpr
	@mkdir -p $(OBJDIR)/gpr
	@mkdir -p $(OBJDIR)/gpr/auxiliary
	@mkdir -p $(OBJDIR)/gpr/dimer
	@mkdir -p $(OBJDIR)/gpr/prior
	@mkdir -p $(OBJDIR)/gpr/covariance_functions
	@mkdir -p $(OBJDIR)/gpr/observation_models
	@mkdir -p $(OBJDIR)/gpr/ml
	@mkdir -p $(OBJDIR)/managers
	@mkdir -p $(OBJDIR)/managers/io
	@echo ' '
	@echo 'Building options:'
	@echo -e '   Compiler:        $(CXX)'
	@echo -e '   Flags:           $(CXXFLAGS)'
	@echo -e '   Extra options:   $(EXTRA_OPTS)'
	@echo -e '   Executable name: $(EXE_NAME)'
	@echo ' '

# Build object files and print out their names
$(OBJDIR)/%.o: %.cpp
	@echo 'Building file: $<'
	@$(CXX) $(filter $@.cpp,$(FILTER)) $(CXXFLAGS) $(INCS_PATHS) $(INCL) $(EXTRA_OPTS) -c $< -o $@

# Create lib file
make_exec: $(OBJECTS)
	$(CXX) -o $(EXE_NAME) $(OBJECTS) $(LIBS_PATHS) $(LIBS)

# Other targets
clean:
	-$(RM) $(OBJDIR) $(EXE_NAME)

.PHONY: all clean
.SECONDARY:
