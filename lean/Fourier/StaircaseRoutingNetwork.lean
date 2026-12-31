import Fourier.StaircaseRoutingSwitch

/-!
# Computing controls, moving payloads, and cleaning the tape

The comparator program sees only name data and the unchanged operation
descriptions. The saved comparison bits select permutations of arbitrary
payload registers. The same name program can therefore erase the controls
after the data move.
-/

namespace Fourier.Staircase.Routing
open CliffordT CliffordT.Reversible CliffordT.Boolean CliffordT.Boolean.Arithmetic

variable {n k w d m r : ℕ}

abbrev Switches (t : ℕ) := List (Fin t × Comparator.Gate)

structure Trace (n k : ℕ) where
  tape : Program n k
  switches : Switches (n+k)

def replay (x : Bits n) : Switches n → Equiv.Perm ℕ
  | [] => Equiv.refl _
  | (a,g) :: rest => (replay x rest).trans (Frame.toggle g.1 g.2 (x a))

def Trace.route (p : Trace n k) (x : Bits n) := replay (p.tape.values x) p.switches

def finish (w d : ℕ) : Comparator.Net → ℕ → ℕ
  | [], k => k
  | _::s, k => finish w d s (Frame.next k w d)

theorem finish_eq (w d : ℕ) (s : Comparator.Net) (k : ℕ) :
    finish w d s k = k + s.length * (5*d+6*w) := by
  induction s generalizing k with
  | nil => simp [finish]
  | cons g gs ih => rw [finish,ih,Frame.next,Frame.muxEnd,List.length_cons]; ring

theorem finish_ge (w d : ℕ) (s : Comparator.Net) (k : ℕ) : k ≤ finish w d s k := by
  rw [finish_eq]; omega

variable (head : Fin d → Fin w)

def capture : (s : Comparator.Net) → {k : ℕ} → Arithmetic.Frame n k w → Fin (n+k) →
    Trace n (finish w d s k)
  | [], _, f, _ => ⟨f.tape,[]⟩
  | g::s, k, f, z =>
    let t := capture s (f.compareSwap head g z) (lift (Frame.next_ge k w d) z)
    let a := lift (finish_ge w d s (Frame.next k w d)) (f.control head g z)
    ⟨t.tape,(a,g)::t.switches⟩

variable (s : Comparator.Net) (f : Arithmetic.Frame n k w) (z : Fin (n+k))

theorem capture_keeps :
    Keeps f.tape (capture head s f z).tape := by
  induction s generalizing k with
  | nil => exact keeps_refl _
  | cons g gs ih =>
    rw [capture]
    exact (f.compare_keeps head g z).trans (ih _ _) (Frame.next_ge _ _ _)

theorem capture_net : (capture head s f z).switches.map Prod.snd = s := by
  induction s generalizing k with
  | nil => rfl
  | cons g gs ih => rw [capture,List.map_cons]; exact congrArg (g :: ·) (ih _ _)

theorem capture_route (x : Bits n) (hz : f.tape.values x z = false) :
    (capture head s f z).route x = Comparator.route (Frame.key head) s (f.bits x) := by
  induction s generalizing k with
  | nil => rfl
  | cons g gs ih =>
    let r := f.compareSwap head g z
    let y := lift (Frame.next_ge k w d) z
    let t := capture head gs r y
    let a := lift (finish_ge w d gs (Frame.next k w d)) (f.control head g z)
    have ha : t.tape.values x a = Comparator.switch (Frame.key head) g (f.bits x) :=
      ((capture_keeps head gs r y).use _ x _).trans (f.control_bit head g z x hz)
    have hy : r.tape.values x y = false := ((f.compare_keeps head g z).use _ x z).trans hz
    change (t.route x).trans (Frame.toggle g.1 g.2 (t.tape.values x a)) = _
    rw [ha,Comparator.route,← f.compare_bits head g z x hz,ih r y hy]
    rfl

def switchWord (m r : ℕ) (c : Fin n) (g : Comparator.Gate) :
    List (Reversible (n + m*r)) :=
  if h : g.1 < g.2 ∧ g.2 < m then
    record r c ⟨g.1,h.1.trans h.2⟩ ⟨g.2,h.2⟩ (fun e => h.1.ne (congrArg Fin.val e))
  else []

def word (m r : ℕ) (u : Switches n) : List (Reversible (n + m*r)) :=
  u.flatMap fun a => switchWord m r a.1 a.2

theorem word_correct (u : Switches n) (hs : Comparator.Supported id m (u.map Prod.snd))
    (x : Bits n) (y : ℕ → Bits r) :
    execute (word m r u) (bank m x y) = bank m x (y ∘ replay x u) ∧
    bill (word m r u) = u.length * (17*r) := by
  induction u generalizing y with
  | nil => exact ⟨rfl,by simp [word,bill]⟩
  | cons a u ih =>
    obtain ⟨c,g⟩ := a
    obtain ⟨i,hi,j,hj,e,lt⟩ := hs g (by simp)
    subst g
    have ok : (id i,id j).1 < (id i,id j).2 ∧ (id i,id j).2 < m := ⟨lt,hj⟩
    have ht : Comparator.Supported id m (u.map Prod.snd) :=
      fun g hg => hs g (List.mem_cons_of_mem _ hg)
    obtain ⟨h₁,h₂⟩ := ih ht (y ∘ Frame.toggle i j (x c))
    simp only [word,List.flatMap_cons,execute_append,bill_append,switchWord,dif_pos ok,
      record_eval,record_cost,List.length_cons]
    refine ⟨h₁,?_⟩
    change 17 * r + bill (word m r u) = _
    rw [h₂,Nat.add_comm,Nat.add_mul,Nat.one_mul]

def Trace.raw (p : Trace n k) (m r : ℕ) : List (Reversible (n+k+m*r)) :=
  let a := p.tape.compute (N := n+k+m*r) (by omega)
  a ++ word m r p.switches ++ a.reverse

def Trace.circuit (p : Trace n k) (m r : ℕ) := lower (p.raw m r)

private theorem opened (p : Program n k) (x : Bits n) (y : ℕ → Bits r) (m : ℕ) :
    execute (p.compute (N := n+k+m*r) (by omega)) (layout k x (pack m y)) =
      bank m (p.values x) y := by
  obtain ⟨lo,hi⟩ := p.compute_correct (N := n+k+m*r) (by omega) x
    (layout k x (pack m y)) (layout_input _ _) (layout_zero _ _)
  funext j
  cases j using Fin.addCases with
  | left i => rw [bank_control]; exact lo i
  | right i =>
    rw [hi _ (by simp),bank,Fin.append_right]
    exact layout_output x (pack m y) i

theorem Trace.basis (p : Trace n k) (hs : Comparator.Supported id m (p.switches.map Prod.snd))
    (x : Bits n) (y : ℕ → Bits r) :
    eval (p.circuit m r) (EuclideanSpace.basisFun _ ℂ (layout k x (pack m y))) =
      EuclideanSpace.basisFun _ ℂ (layout k x (pack m (y ∘ p.route x))) := by
  rw [Trace.circuit,eval_lower_basis,Trace.raw,execute_append,execute_append,
    opened,(word_correct p.switches hs _ _).1,← opened,execute_reverse]
  rfl

theorem Trace.gates (p : Trace n k) (hs : Comparator.Supported id m (p.switches.map Prod.snd))
    (r : ℕ) : (p.circuit m r).length ≤ 30*k + p.switches.length * (17*r) := by
  have price := (word_correct p.switches hs (fun _ => false) (r := r) (fun _ _ => false)).2
  rw [Trace.circuit,← bill_eq_length,Trace.raw,bill_append,bill_append,bill_reverse,
    p.tape.compute_bill,price]
  have := p.tape.cost_le
  omega

theorem sort_gates (h r : ℕ) :
    ((capture head (Comparator.sort h id) f z).circuit (2^h) r).length ≤
      30*k + 2^h * h^2 * (30*(5*d+6*w) + 17*r) := by
  have hs : Comparator.Supported id (2^h)
      ((capture head (Comparator.sort h id) f z).switches.map Prod.snd) := by
    rw [capture_net]; exact Comparator.sort_support _ _
  have hlen := congrArg List.length (capture_net head (Comparator.sort h id) f z)
  rw [List.length_map] at hlen
  refine ((capture head (Comparator.sort h id) f z).gates hs r).trans ?_
  rw [hlen,finish_eq]
  have cap := Nat.mul_le_mul_right (30*(5*d+6*w) + 17*r) (Comparator.sort_price h id)
  linarith only [cap]

end Fourier.Staircase.Routing
