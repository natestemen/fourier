import Fourier.FmmPrefixBank
import Fourier.BooleanTreeMux

/-!
# Simultaneously compiled descriptor and prefix queries

Each public descriptor has one shared gather operation for every source
and every request. A binary multiplexer per request chooses its answer.
Unused descriptor addresses have an empty block. This keeps uniform
superpositions over the padded descriptor register well-defined.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare

namespace Tag

def decode (d j : ℕ) : Option (Tag d) :=
  if j = 0 then some none
  else if j = 1 then some (some (.inl false))
  else if j = 2 then some (some (.inl true))
  else if h : (j-3)/4 < d then
    some (some (.inr (⟨(j-3)/4,h⟩,decide ((j-3)/2 % 2 = 1),decide ((j-3) % 2 = 1))))
  else none

theorem decode_number {d : ℕ} (t : Tag d) : decode d (number t) = some t := by
  rcases t with _|(i|⟨l,p,q⟩)
  · rfl
  · cases i <;> rfl
  · unfold decode number
    cases p <;> cases q <;> simp only [Bool.toNat_true,Bool.toNat_false] <;>
      split_ifs <;> try omega
    all_goals simp [Fin.ext_iff]; omega

theorem number_of_decode {d j : ℕ} {t : Tag d} (e : decode d j = some t) : number t = j := by
  unfold decode at e
  split_ifs at e <;> try contradiction
  all_goals cases e
  all_goals simp only [number]
  all_goals try simp_all
  by_cases a : (j-3)/2 % 2 = 1 <;> by_cases b : (j-3) % 2 = 1 <;>
    simp [a,b] <;> omega

end Tag

namespace Rect.Bank

variable {n k h d b g l : ℕ} (B : Bank n k h d b) (side : Bool) (r : ℕ)

def inheritTape (le : k ≤ l) (Q : Program n l) : Bank n l h d b :=
  ⟨⟨Q,lift le B.z,lift le B.one,fun j => lift le ∘ B.source j,
    fun j => lift le ∘ B.val j,fun j => lift le ∘ B.request j⟩,fun j => lift le ∘ B.future j⟩

theorem preserve (t : Tag d) (x : Bits n) (i : Fin (2^h))
    (le : k ≤ l) (Q : Program n l) (keep : Keeps B.tape Q) :
    (B.inheritTape le Q).total side t r x i = B.total side t r x i := by
  have up (v : Word (d+1) (n+k)) : Q.values x ∘ (lift le ∘ v) = B.tape.values x ∘ v :=
    funext fun j => keep.use le x _
  simp only [total,inheritTape,up,keep.read]

abbrev Outputs (h b : ℕ) := Fin (2^h) × Fin b

def job (j : ℕ) (le : k ≤ l) (Q : Program n l) : Emission (Outputs h b) n l :=
  match Tag.decode d j with
  | none => ⟨l,le_rfl,Q,fun _ => lift le B.z⟩
  | some t =>
    let A := B.inheritTape le Q
    let v := A.result side t r
    ⟨A.last side t,A.ge side t,v.tape,fun i => v.reg (Gather.ask i.1) i.2⟩

theorem job_keeps (j : ℕ) (le : k ≤ l) (Q : Program n l) :
    Keeps Q (B.job side r j le Q).ports.tape := by
  unfold job
  split
  · exact keeps_refl _
  · exact Bank.keeps (B.inheritTape le Q) _ _ _

theorem job_price (j : ℕ) (le : k ≤ l) (Q : Program n l) :
    (B.job side r j le Q).last ≤ l + price h d b := by
  unfold job
  split
  · exact Nat.le_add_right _ _
  · exact Bank.cost _ _ _

def loop : Loop (Outputs h b) n k where
  make j _ le Q := B.job side r j le Q
  keeps j _ le Q := B.job_keeps side r j le Q

def allTags (g : ℕ) := (B.loop side r).compile B.tape B.z (2^g)

def answer (x : Bits n) (i : Fin (2^h)) (j : ℕ) :=
  match Tag.decode d j with
  | none => 0
  | some t => B.total side t r x i % 2^b

theorem job_correct (x : Bits n) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true) (i : Fin (2^h)) (j : ℕ)
    (le : k ≤ l) (Q : Program n l) (keep : Keeps B.tape Q) :
    value (fun u => (B.job side r j le Q).ports.bits x (i,u)) = B.answer side r x i j := by
  unfold job answer
  have hz' := (keep.use le x _).trans hz
  have ho' := (keep.use le x _).trans ho
  split
  · exact read_zeros Q x _ hz' _
  · next t _ =>
      exact ((B.inheritTape le Q).query side t r x hz' ho' i).trans
        (congrArg (· % 2^b) (B.preserve side r t x i le Q keep))

theorem all_correct (x : Bits n) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true) (i : Fin (2^h)) (j : ℕ) (hj : j < 2^g) :
    value (fun u => (B.allTags side r g).ports.bits x (j,i,u)) = B.answer side r x i j :=
  (B.loop side r).compile_correct B.tape B.z x
    (fun w v => value (fun u => v (i,u)) = B.answer side r x i w)
    (fun w _ _ le Q keep => B.job_correct side r x hz ho i w le Q keep) j hj

variable (addr : Fin (2^h) → Word g (n+k))

def mux : Multiplex.Table n (B.allTags side r g).last g b :=
  let p := B.allTags side r g
  ⟨p.ports.tape,lift p.ge B.z,
    fun i => if e : i < 2^h then lift p.ge ∘ addr ⟨i,e⟩ else fun _ => lift p.ge B.z,
    fun i j => if e : i < 2^h then fun u => p.ports.output (j,⟨i,e⟩,u)
      else fun _ => lift p.ge B.z⟩

def run := (B.mux side r addr).run (2^h)

theorem run_keeps : Keeps B.tape (B.run side r addr).tape :=
  ((B.loop side r).compile_keeps _ _ _).trans ((B.mux side r addr).keeps _) (B.allTags side r g).ge

theorem run_ge : k ≤ (B.mux side r addr).batch.size (2^h) :=
  (B.allTags side r g).ge.trans ((B.mux side r addr).ge _)

def bill (g h d b : ℕ) := 2^g * price h d b + 2^h * (2^g*(3*b))

theorem run_price : (B.mux side r addr).batch.size (2^h) ≤ k + bill g h d b := by
  rw [bill,←add_assoc]
  exact ((B.mux side r addr).price _).trans (Nat.add_le_add_right
    ((B.loop side r).compile_size B.tape B.z
      (fun j _ _ e Q => B.job_price side r j e Q)) _)

theorem run_correct (x : Bits n) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true) (i : Fin (2^h)) :
    value (fun u => (B.run side r addr).bits x (i.val,u)) =
      B.answer side r x i (read B.tape (addr i) x) := by
  let T := B.mux side r addr
  let p := B.allTags side r g
  have E : Keeps B.tape p.ports.tape := (B.loop side r).compile_keeps _ _ _
  have e : read T.P (T.address i) x = read B.tape (addr i) x := by
    simp only [T,mux,dif_pos i.isLt,Fin.eta]
    exact E.read p.ge x _
  refine (T.query x i i.isLt).trans ?_
  rw [e]
  have w (j : ℕ) : T.words i j = fun u => p.ports.output (j,i,u) := by
    simp only [T,mux,dif_pos i.isLt,Fin.eta,p]
  rw [w]
  exact B.all_correct side r (g := g) x hz ho i _ (value_lt _)

end Rect.Bank
end Fourier.Fmm
