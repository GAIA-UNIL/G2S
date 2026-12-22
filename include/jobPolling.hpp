#ifndef G2S_JOB_POLLING_HPP
#define G2S_JOB_POLLING_HPP

#include <chrono>
#include <thread>

namespace g2s {

// Check completion immediately, then aim for 50 ms between checks. Count
// request time toward the interval and never catch up in bursts.
class JobPolling {
	using Clock=std::chrono::steady_clock;
	Clock::time_point nextCheck=Clock::now();
	Clock::time_point nextProgress=nextCheck;

public:
	void waitForNextCheck(){
		std::this_thread::sleep_until(nextCheck);
		nextCheck=Clock::now()+std::chrono::milliseconds(50);
	}

	// Keep the more expensive progress and log requests at their old cadence.
	bool progressDue(){
		const auto now=Clock::now();
		if(now<nextProgress) return false;
		nextProgress=now+std::chrono::milliseconds(600);
		return true;
	}
};

} // namespace g2s
#endif
