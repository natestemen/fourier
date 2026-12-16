import Fourier.BooleanLoader
import Fourier.FmmInstalled

/-!
# Physical prefix payloads for an entire particle bank

The shared computation is run only once per tree digit. The loader
retains exactly the answers for the requested lanes and clears the
sorting and arithmetic workspace. Payloads have a common binary layout:
the two R-bit counts followed by their live control.
-/

namespace Fourier.Fmm.Rect
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior

structure Dictionary (h d : ℕ) where
  source : Fin (2^h) → Bits (d+1)
  weight : Fin (2^h) → ℕ

structure Command (d : ℕ) where
  slot : ℕ
  query : Bits (d+1)
  partner : Bits (d+1)
  enabled : Bool

variable {n c h d b g k : ℕ}

def Dictionary.get (D : Dictionary h d) (b : ℕ) (side : Bool) (slot : ℕ)
    (query : Bits (d+1)) (r : ℕ) (window : Bits (d+1)) :=
  match Tag.decode d slot with
  | none => 0
  | some t => (∑ j : Fin (2^h), if
      key side t (D.source j) = key (!side) t query ∧ high r (D.source j) = window
      then D.weight j else 0) % 2^b

theorem Dictionary.cap (D : Dictionary h d) (b : ℕ) (side : Bool) (slot : ℕ)
    (q : Bits (d+1)) (r : ℕ) (w : Bits (d+1)) : D.get b side slot q r w < 2^b := by
  unfold get
  split
  · positivity
  · exact Nat.mod_lt _ (by positivity)

def Command.lower (u : Command d) (j : Fin (d+1)) := high j.val (Function.update u.partner j false)
def Command.upper (u : Command d) (j : Fin (d+1)) := high (j.val+1) u.partner

def Command.payload (u : Command d) (D : Dictionary h d) (b : ℕ) (side : Bool)
    (j : Fin (d+1)) : Bits (b+b+1) :=
  Fin.append (Fin.append (Digit.binary b (D.get b side u.slot u.query j.val (u.lower j)))
    (Digit.binary b (D.get b side u.slot u.query (j.val+1) (u.upper j)))) (fun _ => u.enabled)

theorem Command.stable (D : Dictionary h d) (b : ℕ) (side : Bool) (j : Fin (d+1))
    (u v : Command d) (slot : u.slot = v.slot) (key : u.query = v.query)
    (live : u.enabled = v.enabled) (same : ∀ l ≠ j, u.partner l = v.partner l) :
    u.payload D b side j = v.payload D b side j := by
  have lo : u.lower j = v.lower j := by
    apply (high_eq _ _ _).mpr
    intro l _
    by_cases e : l = j
    · subst l; simp
    · simp [e,same l e]
  have hi : u.upper j = v.upper j :=
    (high_eq _ _ _).mpr (fun l hl => same l (by omega))
  rw [payload,payload,lo,hi,slot,key,live]

namespace Bank
variable (B : Bank n c h d b) (side : Bool)
    (addr : Fin (2^h) → Word g (n+c)) (x : Bits n)

def dictionary : Dictionary h d :=
  ⟨fun j => B.tape.values x ∘ B.source j,fun j => read B.tape (B.val j) x⟩

def record (i : Fin (2^h)) (live : Fin (n+c)) : Command d :=
  ⟨read B.tape (addr i) x,B.tape.values x ∘ B.request i,
    B.tape.values x ∘ B.future i,B.tape.values x live⟩

theorem at_level (i : Fin (2^h)) (r : ℕ) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true) :
    value (fun u => (B.run side r addr).bits x (i.val,u)) =
      (B.dictionary x).get b side (read B.tape (addr i) x)
        (B.tape.values x ∘ B.request i) r (high r (B.tape.values x ∘ B.future i)) :=
  B.run_correct side r addr x hz ho i

variable (j : Fin (d+1)) (i : Fin (2^h)) (live : Fin (n+c))

def fields : Word (b+b+1) (n+twoCash g h d b c) :=
  Fin.append (Fin.append (B.child side addr j i) (B.parent side addr j i))
    (fun _ => lift (twoCash_ge _ _ _ _ _) live)

theorem child_at (hz : B.tape.values x B.z = false) (ho : B.tape.values x B.one = true) :
    read (B.second side addr j).tape (B.child side addr j i) x =
      (B.dictionary x).get b side (read B.tape (addr i) x)
        (B.tape.values x ∘ B.request i) j.val
        (high j.val (Function.update (B.tape.values x ∘ B.future i) j false)) := by
  let e := oneCash_ge g h d b c
  let A := B.after side addr j
  have keep : Keeps B.tape A.tape := B.lane_keeps _ _ _
  have hz' : A.tape.values x A.z = false := (keep.use e x _).trans hz
  have ho' : A.tape.values x A.one = true := (keep.use e x _).trans ho
  have dict : A.dictionary x = B.dictionary x := by
    have f : (A.dictionary x).source = (B.dictionary x).source :=
      funext fun u => funext fun v => keep.use e x _
    have g : (A.dictionary x).weight = (B.dictionary x).weight :=
      funext fun u => keep.read e x _
    exact congrArg₂ Dictionary.mk f g
  have slot : read A.tape (afterAddr addr d b i) x = read B.tape (addr i) x := keep.read e x _
  have query : A.tape.values x ∘ A.request i = B.tape.values x ∘ B.request i :=
    funext fun u => keep.use e x _
  have future : A.tape.values x ∘ A.future i =
      Function.update (B.tape.values x ∘ B.future i) j false := by
    refine Eq.trans (show _ = B.tape.values x ∘ (B.leftBank j).future i from
      funext fun u => keep.use e x _) ?_
    funext u
    by_cases h : u = j
    · subst u; simp [leftBank,hz]
    · simp [leftBank,h]
  exact ((B.child_read side addr j x i).trans
    (A.at_level side (afterAddr addr d b) x i j.val hz' ho')).trans
      (by rw [dict,slot,query,future])

theorem digits_eq {k m : ℕ} (P : Program n k) (w : Word m (n+k))
    (x : Bits n) {v : ℕ} (e : read P w x = v) :
    P.values x ∘ w = Digit.binary m v :=
  Digit.value_injective (e.trans (Digit.binary_value _ _
    (e ▸ (show read P w x < 2^m from Compare.value_lt _))).symm)

theorem bit_eq (hz : B.tape.values x B.z = false) (ho : B.tape.values x B.one = true) :
    (B.second side addr j).tape.values x ∘ B.fields side addr j i live =
      (B.record addr x i live).payload (B.dictionary x) b side j := by
  unfold fields
  erw [join_bits,join_bits]
  have h₁ := B.child_at side addr x j i hz ho
  have h₂ := (B.parent_read side addr j x i).trans (B.at_level side addr x i (j.val+1) hz ho)
  exact congrArg₂ Fin.append (congrArg₂ Fin.append (digits_eq _ _ x h₁) (digits_eq _ _ x h₂))
    (funext fun _ => (B.both_keeps side addr j).use (twoCash_ge _ _ _ _ _) x _)

end Bank
end Fourier.Fmm.Rect
