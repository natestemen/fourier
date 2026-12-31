import Fourier.StaircaseRoutingRun

/-!
# Passing sorted names to both children

Copy only the names into a fresh bank, permute that copy by the very
same selector used on the payloads, and keep it until both children
have finished. The original names are still available for the inverse.
-/

namespace Fourier.Staircase.Routing.Join
open CliffordT CliffordT.Reversible CliffordT.Boolean CliffordT.Boolean.Arithmetic

variable {n k h d b r t D C : ℕ} (B : Gather.Bank n k h d b)

def sourceWires : Word (2^h*d) (n+k) := fun i =>
  let p := finProdFinEquiv.symm i
  B.request p.1 p.2

def sourceNames (x : Bits n) (i : ℕ) : Bits d :=
  if hi : i < 2^h then B.tape.values x ∘ B.request ⟨i,hi⟩ else fun _ => false

def sortedNames (x : Bits n) := sourceNames B x ∘ route B x

theorem source_eq (x : Bits n) :
    B.tape.answer (sourceWires B) x = pack (2^h) (sourceNames B x) := by
  funext i
  obtain ⟨⟨a,j⟩,rfl⟩ := finProdFinEquiv.surjective i
  simp only [Program.answer,sourceWires,pack,Equiv.symm_apply_apply,sourceNames,
    dif_pos a.isLt,Function.comp_apply]

theorem scratch_ge (h d b k : ℕ) : k ≤ scratch h d b k :=
  ((Gather.Bank.ge h d b k).trans (Nat.le_add_right _ _)).trans
    (finish_ge b b (Comparator.sort h id) _)

def copyNames :=
  lower (B.tape.oracle (scratch_ge h d b k) (sourceWires B))

def nameWord := copyNames B ++ move B d

theorem name_action (x : Bits n) :
    eval (nameWord B)
      (ket (layout (scratch h d b k) x (fun _ => false))) =
      ket (layout (scratch h d b k) x (pack (2^h) (sortedNames B x))) := by
  have copy :
      eval (copyNames B) (ket (layout (scratch h d b k) x (fun _ => false))) =
        ket (layout (scratch h d b k) x (pack (2^h) (sourceNames B x))) := by
    rw [copyNames,ket,eval_lower_basis,Program.execute_oracle]
    have he : B.tape.addAnswer (sourceWires B) x (fun _ => false) =
        B.tape.answer (sourceWires B) x := by funext; simp [Program.addAnswer]
    rw [he,source_eq]
  rw [nameWord,eval_append,copy]
  exact forward B x _

theorem name_return (x : Bits n) :
    eval (CliffordT.reverse (nameWord B))
      (ket (layout (scratch h d b k) x (pack (2^h) (sortedNames B x)))) =
      ket (layout (scratch h d b k) x (fun _ => false)) := by
  rw [eval_reverse,←name_action]
  exact (eval _).symm_apply_apply _

theorem name_at (x : Bits n) (hz : B.tape.values x B.z = false) (i : Fin (2^h)) :
    sortedNames B x i.val =
      B.tape.values x ∘ B.request ⟨route B x i.val,(route_lt B x hz _).mpr i.isLt⟩ := by
  rw [sortedNames,Function.comp_apply,sourceNames,dif_pos ((route_lt B x hz _).mpr i.isLt)]

namespace Sizes
variable (a : Sizes t D C h d b r k)

include a in
theorem words : 2^h * d ≤ 4*t*D^4 := by
  have one := Nat.one_le_pow 2 (h+1) (by omega)
  refine le_trans ?_ a.factor
  have hu := Nat.mul_le_mul (Nat.mul_le_mul_left (2^h) one)
    (by omega : d ≤ d+b+r+1)
  simpa using hu

include a in
theorem label_memory : scratch h d b k + 2^h*d ≤ t*((C+252)*D^4) := by
  linarith only [a.memory,a.words]

include a in
theorem label_price : 2 * (nameWord B).length ≤ t*((120*C+34800)*D^4) := by
  have cp : (copyNames B).length ≤ 30*k+2^h*d := B.tape.oracle_gates_le _ _
  have more := Nat.mul_le_mul_left (2^h*(h+1)^2)
    (by omega : d+b+d+1 ≤ 2*(d+b+r+1))
  rw [nameWord,List.length_append]
  linarith only [cp,gates B d,a.factor,a.words,a.expand,more,Nat.zero_le (t*D^4)]

end Sizes

def prepare (a : Sizes t D C h d b r k) : Prepare (n+scratch h d b k+2^h*d) t D C :=
  ⟨nameWord B,a.label_price B⟩

end Fourier.Staircase.Routing.Join
