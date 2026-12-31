import Fourier.StaircaseActiveSeeded

/-!
# Local generation charges on an exchange tape

The premise per piece allows time for emitting its gates and
additional startup time per approximation slot. This section adds
these charges over the synchronized streams and both nested cuts.
It does not assume a global generation-time estimate.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Budget CliffordT Primary Stream

variable {N q p r h k l x m b t w g a e u d : ℕ} {P : Machine.Program}
    {req : Requests N q} {A B Z : Point N q} {xs ys : Tape q}

def expense (xs : Tape q) (h : ℕ) := ((words xs).length + ticks xs)*h

theorem expense_append : expense (xs ++ ys) h = expense xs h + expense ys h := by
  rw [expense,expense,expense,words_append,List.length_append,ticks_append]
  ring

theorem expense_single (i : Piece q) : expense [i] h = (i.word.length+i.ticks)*h := by
  simp [expense,words,ticks]

structure Timed (P : Machine.Program) (req : Requests N q) (p r h : ℕ)
    (A B : Point N q) (xs : Tape q) (k w : ℕ) : Prop where
  runs : Runs P req p r A B xs k w
  bounded : k ≤ expense xs h

theorem Timed.append (first : Timed P req p r h A B xs k w)
    (last : Timed P req p r h B Z ys l t) :
    Timed P req p r h A Z (xs ++ ys) (k+l) (max w t) :=
  ⟨first.runs.append last.runs,(Nat.add_le_add first.bounded last.bounded).trans_eq
    expense_append.symm⟩

theorem Timed.single {i : Piece q} (job : Fragment P req p r A B i.kids i.word i.ticks k w)
    (cost : k ≤ (i.word.length+i.ticks)*h) :
    Timed P req p r h A B [i] k w :=
  ⟨Runs.single job,cost.trans_eq (expense_single _).symm⟩

variable {η : Type} (o : Program η q b m)

theorem startup (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (ok : o.Cells x d) :
    fee b m x ≤ units b m*expansion*16 := by
  obtain ⟨a,H,J,eq⟩ := ok.shape
  have hp : 0 < M := by decide
  have hb := hp.trans_le big
  have first := aligned_cap (outer_schedule J hx big wide) (by unfold Stream.count;positivity)
    (outer_layout hx big wide J)
  have second := aligned_cap (inner_schedule J hx big) (by unfold activeCount;positivity)
    (inner_layout hx big J)
  have mb : b ≤ M*b := Nat.le_mul_of_pos_left _ hp
  have mul := Nat.le_mul_of_pos_right (M*b) expansion_pos
  have hvol := Nat.zero_le (volume b m*expansion)
  unfold fee innerTicks units
  unfold Stream.count at first
  unfold activeCount at second
  linarith only [first,second,mb,mul,hvol,hb,bits_fit big wide]

theorem generation (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8)
    (pos : 0 < g) (ok : o.Cells x (g*(sizeBits N+p)^7)) :
    expense (o.tape x) (a*(sizeBits N+p)^e) ≤
      units b m*(expansion*((g+16)*a)*(sizeBits N+p)^(7+e)) := by
  have hp : 0 < sizeBits N+p := by unfold sizeBits; omega
  have one : 1 ≤ (sizeBits N+p)^7 := Nat.pow_pos hp
  have bound := o.synced hx big wide ok (by positivity)
  have start := (startup o hx big wide ok).trans
    (Nat.le_mul_of_pos_right _ one)
  rw [expense,o.tape_words,o.tape_ticks hx big wide dense ok]
  apply (Nat.mul_le_mul_right _ (Nat.add_le_add bound start)).trans
  exact le_of_eq (by ring)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
