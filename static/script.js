const battingSelect = document.getElementById('battingTeam');
const bowlingSelect = document.getElementById('bowlingTeam');
const citySelect = document.getElementById('city');
const wicketsSlider = document.getElementById('wickets');
const wicketsLabel = document.getElementById('wicketsLabel');
const predictBtn = document.getElementById('predictBtn');
const errorMsg = document.getElementById('errorMsg');

const boardIdle = document.getElementById('boardIdle');
const boardResult = document.getElementById('boardResult');
const boardCaption = document.getElementById('boardCaption');

const battingName = document.getElementById('battingName');
const bowlingName = document.getElementById('bowlingName');
const battingPct = document.getElementById('battingPct');
const bowlingPct = document.getElementById('bowlingPct');
const leftFill = document.getElementById('leftFill');
const rightFill = document.getElementById('rightFill');
const barSeam = document.getElementById('barSeam');

const statStrip = document.getElementById('statStrip');
const statRuns = document.getElementById('statRuns');
const statBalls = document.getElementById('statBalls');
const statCRR = document.getElementById('statCRR');
const statRRR = document.getElementById('statRRR');

wicketsSlider.addEventListener('input', () => {
  wicketsLabel.textContent = wicketsSlider.value;
});

function fillSelect(select, values) {
  select.innerHTML = '';
  values.forEach(v => {
    const opt = document.createElement('option');
    opt.value = v;
    opt.textContent = v;
    select.appendChild(opt);
  });
}

async function loadMeta() {
  const res = await fetch('/api/meta');
  const meta = await res.json();
  fillSelect(battingSelect, meta.teams);
  fillSelect(bowlingSelect, meta.teams);
  fillSelect(citySelect, meta.cities);

  // sensible defaults: two different teams
  battingSelect.value = meta.teams[0];
  bowlingSelect.value = meta.teams[1];
}

function setError(msg) {
  errorMsg.textContent = msg || '';
}

async function runPrediction() {
  setError('');

  const payload = {
    batting_team: battingSelect.value,
    bowling_team: bowlingSelect.value,
    city: citySelect.value,
    target: document.getElementById('target').value,
    current_score: document.getElementById('currentScore').value,
    overs_completed: document.getElementById('overs').value,
    wickets_fallen: wicketsSlider.value,
  };

  predictBtn.disabled = true;
  predictBtn.textContent = 'Calculating…';

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      setError(data.error || 'Something went wrong.');
      return;
    }

    renderResult(data);
  } catch (e) {
    setError('Could not reach the prediction server. Is app.py running?');
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = 'Get win probability';
  }
}

function renderResult(data) {
  boardIdle.hidden = true;
  boardResult.hidden = false;
  statStrip.hidden = false;

  battingName.textContent = data.batting_team;
  bowlingName.textContent = data.bowling_team;
  battingPct.innerHTML = `${data.batting_win_pct}<small>%</small>`;
  bowlingPct.innerHTML = `${data.bowling_win_pct}<small>%</small>`;

  leftFill.style.width = `${data.batting_win_pct}%`;
  rightFill.style.width = `${data.bowling_win_pct}%`;
  barSeam.style.left = `${data.batting_win_pct}%`;

  statRuns.textContent = data.runs_left;
  statBalls.textContent = data.balls_left;
  statCRR.textContent = data.crr.toFixed(2);
  statRRR.textContent = data.rrr.toFixed(2);

  if (data.decided) {
    boardCaption.textContent = data.batting_win_pct === 100
      ? `${data.batting_team} have already chased the target down.`
      : `${data.batting_team} have run out of overs or wickets.`;
  } else {
    const leader = data.batting_win_pct >= data.bowling_win_pct ? data.batting_team : data.bowling_team;
    boardCaption.textContent = `Model favors ${leader} at this point in the chase.`;
  }
}

predictBtn.addEventListener('click', runPrediction);

// Prevent picking the same team on both sides
function guardSameTeam(changed, other) {
  if (changed.value === other.value) {
    const idx = Array.from(other.options).findIndex(o => o.value !== changed.value);
    if (idx >= 0) other.selectedIndex = idx;
  }
}
battingSelect.addEventListener('change', () => guardSameTeam(battingSelect, bowlingSelect));
bowlingSelect.addEventListener('change', () => guardSameTeam(bowlingSelect, battingSelect));

loadMeta();
